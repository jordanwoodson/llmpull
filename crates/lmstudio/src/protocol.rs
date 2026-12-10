//! The WebSocket API LM Studio's own SDKs and `lms` speak.
//!
//! LM Studio's REST API can start a download but not cancel one, list its
//! files or say how they would fit, so everything here goes through the
//! protocol the app uses itself: one socket per namespace ('system',
//! 'repository', 'llm', 'embedding'), carrying request/response calls and
//! long-lived channels such as a download with its progress.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use llmpull_core::{Error, Result};

use crate::home::Home;

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// LM Studio answers on loopback at once or not at all.
const CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// Most calls answer in milliseconds; listing a repository's files makes LM Studio ask Hugging Face.
pub(crate) const CALL_TIMEOUT: Duration = Duration::from_secs(45);

pub(crate) const NOT_RUNNING: &str = "LM Studio isn't running. Open the app, or start its background service with `lms daemon up`.";
const LOST: &str = "Lost the connection to LM Studio; it may have quit or be restarting.";

/// What arrives on a channel.
#[derive(Debug)]
pub(crate) enum ChannelEvent {
    /// A packet from LM Studio.
    Packet(Value),
    /// LM Studio finished the channel normally.
    Closed,
    /// LM Studio ended the channel with an error; its message, cleaned up.
    Failed(String),
    /// The socket went away before the channel ended.
    Lost,
}

/// Who is waiting for what on one socket.
#[derive(Default)]
struct Routes {
    /// call id -> (endpoint, where to deliver the answer)
    calls: HashMap<u64, (String, oneshot::Sender<Result<Value>>)>,
    channels: HashMap<u64, mpsc::UnboundedSender<ChannelEvent>>,
    closed: bool,
}

/// One authenticated socket to one namespace.
struct Session {
    sink: tokio::sync::Mutex<SplitSink<Socket, Message>>,
    routes: Arc<Mutex<Routes>>,
    next_id: AtomicU64,
}

/// A poisoned lock only means another task panicked mid-update of a routing
/// table; the table is still the best information there is.
fn lock(routes: &Mutex<Routes>) -> MutexGuard<'_, Routes> {
    routes.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The readable part of an LM Studio error: its title's first line, without
/// the stack trace or the request URL it likes to append.
pub(crate) fn error_text(error: &Value) -> String {
    let raw = match error {
        Value::String(text) => text.as_str(),
        other => ["title", "rootTitle", "message"].iter().find_map(|key| other.get(key).and_then(Value::as_str)).unwrap_or(""),
    };
    let line = raw.lines().next().unwrap_or("").trim();
    let line = line.split(" URL: ").next().unwrap_or(line).trim_end_matches('.').trim();
    if line.is_empty() { "LM Studio reported an error without saying what".into() } else { line.to_string() }
}

impl Session {
    async fn open(port: u16, namespace: &str) -> Result<Session> {
        let url = format!("ws://127.0.0.1:{port}/{namespace}");
        let unreachable = || Error::Unavailable(NOT_RUNNING.into());
        let (mut socket, _) = tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(url)).await.map_err(|_| unreachable())?.map_err(|_| unreachable())?;

        // A fresh identity per connection: LM Studio uses it to scope what the
        // client owns, not to decide who may connect.
        let hello = json!({
            "authVersion": 1,
            "clientIdentifier": uuid::Uuid::new_v4().to_string(),
            "clientPasskey": uuid::Uuid::new_v4().to_string(),
        });
        socket.send(Message::text(hello.to_string())).await.map_err(|_| unreachable())?;
        let reply = tokio::time::timeout(HANDSHAKE_TIMEOUT, socket.next()).await.map_err(|_| unreachable())?;
        let reply: Value = match reply {
            Some(Ok(Message::Text(text))) => serde_json::from_str(text.as_str()).unwrap_or(Value::Null),
            _ => return Err(unreachable()),
        };
        if reply.get("success").and_then(Value::as_bool) != Some(true) {
            let reason = error_text(reply.get("error").unwrap_or(&Value::Null));
            return Err(Error::Remote(format!("LM Studio refused the connection: {reason}")));
        }

        let (sink, stream) = socket.split();
        let routes = Arc::new(Mutex::new(Routes::default()));
        tokio::spawn(read(stream, routes.clone()));
        Ok(Session { sink: tokio::sync::Mutex::new(sink), routes, next_id: AtomicU64::new(1) })
    }

    fn is_open(&self) -> bool {
        !lock(&self.routes).closed
    }

    async fn send(&self, message: Value) -> Result<()> {
        self.sink.lock().await.send(Message::text(message.to_string())).await.map_err(|_| Error::Unavailable(LOST.into()))
    }
}

/// Hand every incoming message to whoever is waiting for it, until the socket ends.
async fn read(mut stream: SplitStream<Socket>, routes: Arc<Mutex<Routes>>) {
    while let Some(Ok(message)) = stream.next().await {
        let Message::Text(text) = message else { continue };
        let Ok(message) = serde_json::from_str::<Value>(text.as_str()) else { continue };
        deliver(&routes, message);
    }
    let mut routes = lock(&routes);
    routes.closed = true;
    for (_, (_, waiting)) in routes.calls.drain() {
        let _ = waiting.send(Err(Error::Unavailable(LOST.into())));
    }
    for (_, channel) in routes.channels.drain() {
        let _ = channel.send(ChannelEvent::Lost);
    }
}

fn deliver(routes: &Mutex<Routes>, mut message: Value) {
    let kind = message.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    let id = |key: &str| message.get(key).and_then(Value::as_u64);
    let mut routes = lock(routes);
    match kind.as_str() {
        "rpcResult" | "rpcError" => {
            let Some((_, waiting)) = id("callId").and_then(|id| routes.calls.remove(&id)) else { return };
            let answer = if kind == "rpcResult" {
                Ok(message.get_mut("result").map(Value::take).unwrap_or(Value::Null))
            } else {
                Err(Error::Remote(error_text(message.get("error").unwrap_or(&Value::Null))))
            };
            let _ = waiting.send(answer);
        }
        "channelSend" => {
            if let Some(channel) = id("channelId").and_then(|id| routes.channels.get(&id)) {
                let _ = channel.send(ChannelEvent::Packet(message.get_mut("message").map(Value::take).unwrap_or(Value::Null)));
            }
        }
        "channelClose" | "channelError" => {
            let Some(channel) = id("channelId").and_then(|id| routes.channels.remove(&id)) else { return };
            let event = if kind == "channelClose" { ChannelEvent::Closed } else { ChannelEvent::Failed(error_text(message.get("error").unwrap_or(&Value::Null))) };
            let _ = channel.send(event);
        }
        "communicationWarning" => {
            // A call to an endpoint this LM Studio doesn't have is answered with a
            // warning that names the endpoint but not the call, so match by name.
            if message.get("kind").and_then(Value::as_str) != Some("rpcEndpointUnknown") {
                return;
            }
            let warning = message.get("warning").and_then(Value::as_str).unwrap_or("");
            let unknown: Vec<u64> = routes.calls.iter().filter(|(_, (endpoint, _))| warning.contains(&format!("'{endpoint}'"))).map(|(id, _)| *id).collect();
            for id in unknown {
                if let Some((endpoint, waiting)) = routes.calls.remove(&id) {
                    let _ = waiting.send(Err(Error::Unsupported(format!("this version of LM Studio has no '{endpoint}' call; llmpull may need an update"))));
                }
            }
        }
        _ => {}
    }
}

/// A long-lived exchange with LM Studio: a download, a model being loaded.
pub(crate) struct Channel {
    id: u64,
    session: Arc<Session>,
    events: mpsc::UnboundedReceiver<ChannelEvent>,
    ended: bool,
}

impl Channel {
    /// The next thing LM Studio sends. After the channel has ended this keeps answering `Lost`.
    pub async fn next(&mut self) -> ChannelEvent {
        if self.ended {
            return ChannelEvent::Lost;
        }
        let event = self.events.recv().await.unwrap_or(ChannelEvent::Lost);
        if !matches!(event, ChannelEvent::Packet(_)) {
            self.ended = true;
        }
        event
    }

    /// Send the packet that asks LM Studio to stop, and wait up to `patience`
    /// for it to end the channel, so the same work can be started again
    /// straight away. True when LM Studio confirmed.
    pub async fn cancel(&mut self, packet: Value, patience: Duration) -> bool {
        if self.ended {
            return true;
        }
        if self.session.send(json!({"type": "channelSend", "channelId": self.id, "message": packet})).await.is_err() {
            return false;
        }
        let drained = tokio::time::timeout(patience, async {
            while !self.ended {
                self.next().await;
            }
        })
        .await;
        drained.is_ok()
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        lock(&self.session.routes).channels.remove(&self.id);
    }
}

/// Connections to a running LM Studio, opened on first use and reopened after a loss.
pub(crate) struct Client {
    home: Home,
    /// Set in tests to talk to a stand-in server instead of looking for LM Studio.
    fixed_ports: Option<Vec<u16>>,
    sessions: tokio::sync::Mutex<HashMap<&'static str, Arc<Session>>>,
    /// The port that last worked, tried first.
    port: Mutex<Option<u16>>,
}

impl Client {
    pub fn new(home: Home) -> Client {
        Client { home, fixed_ports: None, sessions: tokio::sync::Mutex::new(HashMap::new()), port: Mutex::new(None) }
    }

    #[cfg(test)]
    pub fn with_ports(home: Home, ports: Vec<u16>) -> Client {
        Client { fixed_ports: Some(ports), ..Client::new(home) }
    }

    /// 'host:port' of the connection in use, when there is one.
    pub fn address(&self) -> Option<String> {
        self.port.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).map(|port| format!("127.0.0.1:{port}"))
    }

    fn remember(&self, port: Option<u16>) {
        *self.port.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = port;
    }

    async fn session(&self, namespace: &'static str) -> Result<Arc<Session>> {
        // Held across the connect so that two callers don't both open a socket.
        let mut sessions = self.sessions.lock().await;
        if let Some(session) = sessions.get(namespace).filter(|session| session.is_open()) {
            return Ok(session.clone());
        }
        sessions.remove(namespace);

        let known = *self.port.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut ports: Vec<u16> = known.into_iter().collect();
        let candidates = self.fixed_ports.clone().unwrap_or_else(|| self.home.candidate_ports());
        ports.extend(candidates.into_iter().filter(|port| Some(*port) != known));

        let mut failure = Error::Unavailable(NOT_RUNNING.into());
        for port in ports {
            match Session::open(port, namespace).await {
                Ok(session) => {
                    let session = Arc::new(session);
                    self.remember(Some(port));
                    sessions.insert(namespace, session.clone());
                    return Ok(session);
                }
                // A refusal is worth reporting over "not running": something did answer.
                Err(error @ Error::Remote(_)) => failure = error,
                Err(_) => {}
            }
        }
        self.remember(None);
        Err(failure)
    }

    /// A request with one answer.
    pub async fn call(&self, namespace: &'static str, endpoint: &str, parameter: Option<Value>) -> Result<Value> {
        self.call_within(namespace, endpoint, parameter, CALL_TIMEOUT).await
    }

    pub async fn call_within(&self, namespace: &'static str, endpoint: &str, parameter: Option<Value>, patience: Duration) -> Result<Value> {
        let session = self.session(namespace).await?;
        let id = session.next_id.fetch_add(1, Ordering::Relaxed);
        let (answer, waiting) = oneshot::channel();
        lock(&session.routes).calls.insert(id, (endpoint.to_string(), answer));

        let mut message = json!({"type": "rpcCall", "endpoint": endpoint, "callId": id});
        if let Some(parameter) = parameter {
            message["parameter"] = parameter;
        }
        let outcome = match session.send(message).await {
            Ok(()) => match tokio::time::timeout(patience, waiting).await {
                Ok(Ok(answer)) => answer,
                Ok(Err(_)) => Err(Error::Unavailable(LOST.into())),
                Err(_) => Err(Error::Remote(format!("LM Studio took more than {}s to answer", patience.as_secs()))),
            },
            Err(error) => Err(error),
        };
        lock(&session.routes).calls.remove(&id);
        outcome
    }

    /// Open a channel; what LM Studio sends on it is read with [`Channel::next`].
    pub async fn channel(&self, namespace: &'static str, endpoint: &str, creation: Value) -> Result<Channel> {
        let session = self.session(namespace).await?;
        let id = session.next_id.fetch_add(1, Ordering::Relaxed);
        let (sender, events) = mpsc::unbounded_channel();
        lock(&session.routes).channels.insert(id, sender);
        let channel = Channel { id, session: session.clone(), events, ended: false };
        session.send(json!({"type": "channelCreate", "endpoint": endpoint, "channelId": id, "creationParameter": creation})).await?;
        Ok(channel)
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! Just enough of LM Studio to test against: the handshake, scripted
    //! answers to calls, and a download channel that can be cancelled.

    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use futures_util::{SinkExt, StreamExt};
    use serde_json::{Value, json};
    use tokio::net::TcpListener;
    use tokio_tungstenite::tungstenite::Message;

    /// How the stand-in answers a call: `Ok(result)` or `Err(error title)`.
    pub type Answer = Box<dyn Fn(&str, &str, &Value) -> Option<std::result::Result<Value, String>> + Send + Sync>;

    #[derive(Default)]
    pub struct Seen {
        /// 'namespace.endpoint' of every call and channel, in order.
        pub requests: Vec<String>,
        /// Creation parameters of channels that were cancelled by the client.
        pub cancelled: Vec<Value>,
    }

    pub struct FakeLmStudio {
        pub port: u16,
        pub seen: Arc<Mutex<Seen>>,
    }

    /// What a channel does once created.
    #[derive(Clone)]
    pub struct ChannelScript {
        /// Packets sent in order, `pause` apart.
        pub packets: Vec<Value>,
        pub pause: Duration,
        /// After the packets: `None` closes normally, `Some(title)` fails with that error.
        pub error: Option<String>,
    }

    pub type Channels = Box<dyn Fn(&str, &str, &Value) -> Option<ChannelScript> + Send + Sync>;

    impl FakeLmStudio {
        pub async fn start(answer: Answer, channels: Channels) -> FakeLmStudio {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("a free port");
            let port = listener.local_addr().expect("bound").port();
            let seen = Arc::new(Mutex::new(Seen::default()));
            let (answer, channels) = (Arc::new(answer), Arc::new(channels));
            let shared = seen.clone();
            tokio::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    tokio::spawn(serve(stream, shared.clone(), answer.clone(), channels.clone()));
                }
            });
            FakeLmStudio { port, seen }
        }

        pub fn requests(&self) -> Vec<String> {
            self.seen.lock().unwrap().requests.clone()
        }

        pub fn cancelled(&self) -> Vec<Value> {
            self.seen.lock().unwrap().cancelled.clone()
        }
    }

    async fn serve(stream: tokio::net::TcpStream, seen: Arc<Mutex<Seen>>, answer: Arc<Answer>, channels: Arc<Channels>) {
        let mut namespace = String::new();
        let callback = |request: &tokio_tungstenite::tungstenite::handshake::server::Request, response| {
            namespace = request.uri().path().trim_matches('/').to_string();
            Ok(response)
        };
        let Ok(socket) = tokio_tungstenite::accept_hdr_async(stream, callback).await else { return };
        let (mut sink, mut stream) = socket.split();
        // The handshake: any identity is accepted, as LM Studio does.
        let Some(Ok(Message::Text(hello))) = stream.next().await else { return };
        let hello: Value = serde_json::from_str(hello.as_str()).unwrap_or(Value::Null);
        assert_eq!(hello["authVersion"], 1);
        let _ = sink.send(Message::text(json!({"success": true}).to_string())).await;

        let (outgoing, mut queued) = tokio::sync::mpsc::unbounded_channel::<Value>();
        let writer = tokio::spawn(async move {
            while let Some(message) = queued.recv().await {
                if sink.send(Message::text(message.to_string())).await.is_err() {
                    break;
                }
            }
        });
        let mut running: std::collections::HashMap<u64, (tokio::task::JoinHandle<()>, Value)> = std::collections::HashMap::new();
        while let Some(Ok(Message::Text(text))) = stream.next().await {
            let message: Value = serde_json::from_str(text.as_str()).unwrap_or(Value::Null);
            let endpoint = message["endpoint"].as_str().unwrap_or("").to_string();
            match message["type"].as_str().unwrap_or("") {
                "rpcCall" => {
                    seen.lock().unwrap().requests.push(format!("{namespace}.{endpoint}"));
                    let id = message["callId"].clone();
                    let reply = match answer(&namespace, &endpoint, &message["parameter"]) {
                        Some(Ok(result)) => json!({"type": "rpcResult", "callId": id, "result": result}),
                        Some(Err(title)) => json!({"type": "rpcError", "callId": id, "error": {"title": title, "stack": "Error: …\n    at somewhere"}}),
                        None => json!({"type": "communicationWarning", "warning": format!("Unknown RPC endpoint '{endpoint}'."), "kind": "rpcEndpointUnknown"}),
                    };
                    let _ = outgoing.send(reply);
                }
                "channelCreate" => {
                    seen.lock().unwrap().requests.push(format!("{namespace}.{endpoint}"));
                    let id = message["channelId"].as_u64().unwrap_or(0);
                    let creation = message["creationParameter"].clone();
                    let Some(script) = channels(&namespace, &endpoint, &creation) else {
                        let _ = outgoing.send(json!({"type": "channelError", "channelId": id, "error": {"title": format!("Unknown channel endpoint '{endpoint}'.")}}));
                        continue;
                    };
                    let out = outgoing.clone();
                    let task = tokio::spawn(async move {
                        for packet in script.packets {
                            tokio::time::sleep(script.pause).await;
                            let _ = out.send(json!({"type": "channelSend", "channelId": id, "message": packet}));
                        }
                        let _ = out.send(match script.error {
                            None => json!({"type": "channelClose", "channelId": id}),
                            Some(title) => json!({"type": "channelError", "channelId": id, "error": {"title": title}}),
                        });
                    });
                    running.insert(id, (task, creation));
                }
                "channelSend" if message["message"]["type"] == "cancel" => {
                    let id = message["channelId"].as_u64().unwrap_or(0);
                    match running.remove(&id) {
                        Some((task, creation)) if !task.is_finished() => {
                            task.abort();
                            seen.lock().unwrap().cancelled.push(creation);
                            let _ = outgoing.send(json!({"type": "channelError", "channelId": id, "error": {"title": "Download canceled.", "stack": "Error: Download canceled.\n    at somewhere"}}));
                        }
                        _ => {
                            let _ = outgoing.send(json!({"type": "communicationWarning", "warning": "Received channelSend for unknown channel", "kind": "channelUnknown"}));
                        }
                    }
                }
                _ => {}
            }
        }
        for (task, _) in running.into_values() {
            task.abort();
        }
        writer.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    fn home() -> (tempfile::TempDir, Home) {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::at(dir.path());
        (dir, home)
    }

    fn no_channels() -> Channels {
        Box::new(|_, _, _| None)
    }

    #[test]
    fn error_texts() {
        let error = json!({
            "title": "Invalid username or password.. URL: https://huggingface.co/api/models/x/y/revision/main?expand=a. Request ID: Root=1",
            "stack": "Error: Invalid…\n    at somewhere"
        });
        assert_eq!(error_text(&error), "Invalid username or password");
        assert_eq!(error_text(&json!({"rootTitle": "Download canceled."})), "Download canceled");
        assert_eq!(error_text(&json!("plain\nsecond line")), "plain");
        assert_eq!(error_text(&Value::Null), "LM Studio reported an error without saying what");
    }

    #[tokio::test]
    async fn calls_answers_and_errors() {
        let fake = FakeLmStudio::start(
            Box::new(|namespace, endpoint, parameter| match (namespace, endpoint) {
                ("system", "version") => Some(Ok(json!({"version": "9.9.9", "build": 1}))),
                ("system", "echo") => Some(Ok(parameter.clone())),
                ("repository", "broken") => Some(Err("Repository not found. URL: https://example.invalid/x".into())),
                _ => None,
            }),
            no_channels(),
        )
        .await;
        let (_dir, home) = home();
        let client = Client::with_ports(home, vec![fake.port]);

        assert_eq!(client.call("system", "version", None).await.unwrap()["version"], "9.9.9");
        assert_eq!(client.call("system", "echo", Some(json!({"a": 1}))).await.unwrap(), json!({"a": 1}));
        assert_eq!(client.address(), Some(format!("127.0.0.1:{}", fake.port)));
        match client.call("repository", "broken", None).await {
            Err(Error::Remote(text)) => assert_eq!(text, "Repository not found"),
            other => panic!("expected a remote error, got {other:?}"),
        }
        // An endpoint this LM Studio doesn't know is reported at once, not after a timeout.
        match client.call("system", "nosuchthing", None).await {
            Err(Error::Unsupported(text)) => assert!(text.contains("nosuchthing")),
            other => panic!("expected unsupported, got {other:?}"),
        }
        assert_eq!(fake.requests(), vec!["system.version", "system.echo", "repository.broken", "system.nosuchthing"]);
    }

    #[tokio::test]
    async fn nothing_listening_is_unavailable() {
        // A port that was just free: bind, note it, release it.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (_dir, home) = home();
        let client = Client::with_ports(home, vec![port]);
        match client.call("system", "version", None).await {
            Err(Error::Unavailable(text)) => assert!(text.contains("isn't running")),
            other => panic!("expected unavailable, got {other:?}"),
        }
        assert_eq!(client.address(), None);
    }

    #[tokio::test]
    async fn channels_stream_then_close_or_fail() {
        let fake = FakeLmStudio::start(
            Box::new(|_, _, _| None),
            Box::new(|_, endpoint, creation| match endpoint {
                "countTo" => Some(ChannelScript {
                    packets: (1..=creation["n"].as_u64().unwrap_or(0)).map(|n| json!({"n": n})).collect(),
                    pause: Duration::from_millis(1),
                    error: creation["fail"].as_str().map(String::from),
                }),
                _ => None,
            }),
        )
        .await;
        let (_dir, home) = home();
        let client = Client::with_ports(home, vec![fake.port]);

        let mut channel = client.channel("repository", "countTo", json!({"n": 2})).await.unwrap();
        assert!(matches!(channel.next().await, ChannelEvent::Packet(packet) if packet["n"] == 1));
        assert!(matches!(channel.next().await, ChannelEvent::Packet(packet) if packet["n"] == 2));
        assert!(matches!(channel.next().await, ChannelEvent::Closed));
        assert!(matches!(channel.next().await, ChannelEvent::Lost));

        let mut failing = client.channel("repository", "countTo", json!({"n": 0, "fail": "Download failed: aborted"})).await.unwrap();
        assert!(matches!(failing.next().await, ChannelEvent::Failed(text) if text == "Download failed: aborted"));

        let mut unknown = client.channel("repository", "nope", json!({})).await.unwrap();
        assert!(matches!(unknown.next().await, ChannelEvent::Failed(text) if text.contains("Unknown channel endpoint")));
    }

    #[tokio::test]
    async fn cancelling_a_channel_tells_the_server() {
        let fake = FakeLmStudio::start(
            Box::new(|_, _, _| None),
            Box::new(|_, _, _| Some(ChannelScript { packets: vec![json!({"n": 1}); 1000], pause: Duration::from_millis(20), error: None })),
        )
        .await;
        let (_dir, home) = home();
        let client = Client::with_ports(home, vec![fake.port]);
        let mut channel = client.channel("repository", "slow", json!({"id": "abc"})).await.unwrap();
        assert!(matches!(channel.next().await, ChannelEvent::Packet(_)));
        assert!(channel.cancel(json!({"type": "cancel"}), Duration::from_secs(3)).await);
        assert_eq!(fake.cancelled(), vec![json!({"id": "abc"})]);
    }
}
