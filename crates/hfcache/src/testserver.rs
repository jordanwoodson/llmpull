//! A stand-in for the Hub's file server, for the download tests: plain
//! HTTP/1.1 on a local port, with ranges, a token check, and ways to misbehave.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// How a file's requests go wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Trouble {
    /// The first request gets this many bytes, then the connection drops.
    CutAfter(usize),
    /// The first request gets this many bytes, then nothing more, ever.
    StallAfter(usize),
    /// Every request gets bytes of the right length that are not the file's.
    Corrupt,
    /// Every request gets the whole file, whatever range it asked for.
    IgnoreRange,
}

#[derive(Clone, Debug)]
pub(crate) struct Request {
    pub path: String,
    pub range: Option<String>,
    pub authorization: Option<String>,
    pub accept_encoding: Option<String>,
}

struct Served {
    bytes: Vec<u8>,
    etag: String,
    trouble: Option<Trouble>,
}

#[derive(Default)]
struct State {
    files: HashMap<String, Served>,
    /// Path to the address it redirects to.
    redirects: HashMap<String, String>,
    requests: Vec<Request>,
    token: Option<String>,
}

pub(crate) struct Server {
    /// 'http://127.0.0.1:<port>'
    pub url: String,
    state: Arc<Mutex<State>>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Server {
    pub(crate) async fn start() -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a local port");
        let url = format!("http://{}", listener.local_addr().expect("an address"));
        let state = Arc::new(Mutex::new(State::default()));
        let shared = state.clone();
        let task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(answer(stream, shared.clone()));
            }
        });
        Server { url, state, task }
    }

    pub(crate) fn serve(&self, path: &str, bytes: &[u8], etag: &str) {
        self.state.lock().unwrap().files.insert(path.to_string(), Served { bytes: bytes.to_vec(), etag: etag.to_string(), trouble: None });
    }

    pub(crate) fn trouble(&self, path: &str, trouble: Trouble) {
        self.state.lock().unwrap().files.get_mut(path).expect("a served file").trouble = Some(trouble);
    }

    /// Answer requests for `path` with a redirect to `location`, as the Hub does for files a CDN serves.
    pub(crate) fn redirect(&self, path: &str, location: &str) {
        self.state.lock().unwrap().redirects.insert(path.to_string(), location.to_string());
    }

    /// Answer 401 to anything that doesn't carry this token.
    pub(crate) fn require_token(&self, token: &str) {
        self.state.lock().unwrap().token = Some(token.to_string());
    }

    pub(crate) fn requests(&self) -> Vec<Request> {
        self.state.lock().unwrap().requests.clone()
    }

    pub(crate) fn requests_for(&self, path: &str) -> Vec<Request> {
        self.requests().into_iter().filter(|request| request.path == path).collect()
    }
}

/// What to send back, decided while the state is locked.
enum Reply {
    Status(&'static str),
    Redirect(String),
    File { head: String, body: Vec<u8>, then: Option<Trouble> },
}

async fn answer(mut stream: TcpStream, state: Arc<Mutex<State>>) {
    let mut raw = Vec::new();
    let mut buffer = [0u8; 4096];
    while !raw.windows(4).any(|window| window == b"\r\n\r\n") {
        match stream.read(&mut buffer).await {
            Ok(0) | Err(_) => return,
            Ok(count) => raw.extend_from_slice(&buffer[..count]),
        }
    }
    let text = String::from_utf8_lossy(&raw).to_string();
    let mut lines = text.split("\r\n");
    let path = lines.next().and_then(|line| line.split(' ').nth(1)).unwrap_or("").to_string();
    let headers: HashMap<String, String> =
        lines.filter_map(|line| line.split_once(':')).map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string())).collect();
    let request = Request {
        path: path.clone(),
        range: headers.get("range").cloned(),
        authorization: headers.get("authorization").cloned(),
        accept_encoding: headers.get("accept-encoding").cloned(),
    };

    let reply = {
        let mut state = state.lock().unwrap();
        state.requests.push(request.clone());
        let allowed = state.token.as_ref().is_none_or(|token| request.authorization.as_deref() == Some(&format!("Bearer {token}")));
        let redirect = state.redirects.get(&path).cloned();
        match (redirect, state.files.get_mut(&path)) {
            _ if !allowed => Reply::Status("401 Unauthorized"),
            (Some(location), _) => Reply::Redirect(location),
            (None, None) => Reply::Status("404 Not Found"),
            (None, Some(file)) => {
                let trouble = file.trouble;
                if matches!(trouble, Some(Trouble::CutAfter(_) | Trouble::StallAfter(_))) {
                    // Only the first request is troubled.
                    file.trouble = None;
                }
                let mut bytes = file.bytes.clone();
                if trouble == Some(Trouble::Corrupt) {
                    bytes.iter_mut().for_each(|byte| *byte = byte.wrapping_add(1));
                }
                let start = request
                    .range
                    .as_deref()
                    .filter(|_| trouble != Some(Trouble::IgnoreRange))
                    .and_then(|range| range.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok());
                match start {
                    Some(start) if start >= bytes.len() => Reply::Status("416 Range Not Satisfiable"),
                    Some(start) => Reply::File {
                        head: format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\nContent-Length: {}\r\nETag: \"{}\"\r\nConnection: close\r\n\r\n",
                            bytes.len() - 1,
                            bytes.len(),
                            bytes.len() - start,
                            file.etag
                        ),
                        body: bytes[start..].to_vec(),
                        then: trouble,
                    },
                    None => Reply::File {
                        head: format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"{}\"\r\nConnection: close\r\n\r\n", bytes.len(), file.etag),
                        body: bytes,
                        then: trouble,
                    },
                }
            }
        }
    };

    match reply {
        Reply::Status(status) => {
            let _ = stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes()).await;
        }
        Reply::Redirect(location) => {
            let _ = stream
                .write_all(format!("HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                .await;
        }
        Reply::File { head, body, then } => {
            let _ = stream.write_all(head.as_bytes()).await;
            match then {
                Some(Trouble::CutAfter(count)) => {
                    let _ = stream.write_all(&body[..count.min(body.len())]).await;
                }
                Some(Trouble::StallAfter(count)) => {
                    let _ = stream.write_all(&body[..count.min(body.len())]).await;
                    let _ = stream.flush().await;
                    std::future::pending::<()>().await;
                }
                _ => {
                    let _ = stream.write_all(&body).await;
                }
            }
        }
    }
    let _ = stream.shutdown().await;
}
