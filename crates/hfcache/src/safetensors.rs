//! Just enough of the safetensors format to tell who wrote a weights file and
//! whether all of it is there. A file is an 8-byte little-endian header length,
//! a JSON header, then the tensors' bytes.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use serde_json::Value;

/// The format's own limit on the header's size.
const MAX_HEADER: u64 = 100_000_000;

#[derive(Debug, PartialEq)]
pub(crate) struct Header {
    /// `__metadata__.format`: 'mlx' when MLX saved the file, 'pt' for PyTorch. Empty when not stated.
    pub format: String,
    /// The size the whole file must have for every tensor to be there.
    pub expected_len: u64,
}

pub(crate) fn read_header(path: &Path) -> io::Result<Header> {
    let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_string());
    let mut file = File::open(path)?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len > MAX_HEADER {
        return Err(invalid("header length out of range"));
    }
    let mut raw = vec![0u8; header_len as usize];
    file.read_exact(&mut raw)?;
    let entries: serde_json::Map<String, Value> = serde_json::from_slice(&raw).map_err(|_| invalid("header is not JSON"))?;

    let format = entries.get("__metadata__").and_then(|meta| meta.get("format")).and_then(Value::as_str).unwrap_or("").to_string();
    let data_len = entries
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .filter_map(|(_, tensor)| tensor.get("data_offsets")?.get(1)?.as_u64())
        .max()
        .unwrap_or(0);
    Ok(Header { format, expected_len: 8 + header_len + data_len })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small but valid safetensors file with one tensor of `data_len` bytes.
    pub(crate) fn file_bytes(format: Option<&str>, data_len: usize) -> Vec<u8> {
        let mut header = serde_json::json!({"w": {"dtype": "F16", "shape": [data_len / 2], "data_offsets": [0, data_len]}});
        if let Some(format) = format {
            header["__metadata__"] = serde_json::json!({ "format": format });
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend(std::iter::repeat_n(7u8, data_len));
        bytes
    }

    #[test]
    fn reads_format_and_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let bytes = file_bytes(Some("mlx"), 64);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(read_header(&path).unwrap(), Header { format: "mlx".into(), expected_len: bytes.len() as u64 });

        std::fs::write(&path, file_bytes(None, 16)).unwrap();
        assert_eq!(read_header(&path).unwrap().format, "");
    }

    #[test]
    fn rejects_what_is_not_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        std::fs::write(&path, b"short").unwrap();
        assert!(read_header(&path).is_err());
        std::fs::write(&path, [0xffu8; 32]).unwrap();
        assert!(read_header(&path).is_err());
        let mut bytes = 9u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"not json!");
        std::fs::write(&path, bytes).unwrap();
        assert!(read_header(&path).is_err());
    }
}
