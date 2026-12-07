//! Minimal pure safe Rust Msgpack value codec for Neovim RPC.

use crate::NvimBridgeError;

/// Maximum single Msgpack string/binary/collection length guarded against malformed frames (4 MiB).
const MAX_MSGPACK_LEN: usize = 4 * 1024 * 1024;

/// Dynamic Msgpack value subset used by Neovim Msgpack-RPC frames.
#[derive(Debug, Clone, PartialEq)]
pub enum MsgValue {
    /// Null (`nil`).
    Nil,
    /// Boolean value.
    Bool(bool),
    /// Signed integer.
    Int(i64),
    /// Unsigned integer.
    Uint(u64),
    /// IEEE 754 float64.
    Float(f64),
    /// UTF-8 string.
    Str(String),
    /// Raw byte buffer.
    Bin(Vec<u8>),
    /// Ordered array.
    Array(Vec<MsgValue>),
    /// Ordered key-value map.
    Map(Vec<(MsgValue, MsgValue)>),
    /// Msgpack extension type (used by Neovim Buffer/Window/Tabpage handles).
    Ext(i8, Vec<u8>),
}

impl MsgValue {
    /// Extract string slice if value is [`MsgValue::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extract unsigned integer if representable.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(u) => Some(*u),
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }

    /// Extract boolean if [`MsgValue::Bool`].
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extract array slice if [`MsgValue::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[MsgValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Look up a string key if [`MsgValue::Map`].
    #[must_use]
    pub fn map_get(&self, key: &str) -> Option<&MsgValue> {
        let Self::Map(entries) = self else {
            return None;
        };
        entries.iter().find_map(|(k, v)| {
            if k.as_str() == Some(key) {
                Some(v)
            } else {
                None
            }
        })
    }

    /// Encode this value into `out`.
    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::Nil => out.push(0xc0),
            Self::Bool(false) => out.push(0xc2),
            Self::Bool(true) => out.push(0xc3),
            Self::Uint(u) => encode_uint(*u, out),
            Self::Int(i) => encode_int(*i, out),
            Self::Float(f) => {
                out.push(0xcb);
                out.extend_from_slice(&f.to_be_bytes());
            }
            Self::Str(s) => encode_str(s.as_bytes(), out),
            Self::Bin(b) => encode_bin(b, out),
            Self::Array(items) => {
                encode_array_header(items.len(), out);
                for item in items {
                    item.encode(out);
                }
            }
            Self::Map(entries) => {
                encode_map_header(entries.len(), out);
                for (k, v) in entries {
                    k.encode(out);
                    v.encode(out);
                }
            }
            Self::Ext(kind, data) => encode_ext(*kind, data, out),
        }
    }

    /// Decode a complete Msgpack value starting at `bytes[0]`, returning `(value, bytes_consumed)`.
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), DecodeStatus> {
        let mut cur = Cursor { buf: bytes, pos: 0 };
        let val = decode_value(&mut cur)?;
        Ok((val, cur.pos))
    }
}

/// Decode result distinguishing incomplete TCP/UDS buffers from protocol errors.
#[derive(Debug, PartialEq, Eq)]
pub enum DecodeStatus {
    /// More bytes are needed before a full frame is available.
    Incomplete,
    /// Malformed Msgpack wire bytes.
    Error(String),
}

impl From<DecodeStatus> for NvimBridgeError {
    fn from(value: DecodeStatus) -> Self {
        match value {
            DecodeStatus::Incomplete => Self::Protocol("incomplete msgpack frame".to_string()),
            DecodeStatus::Error(msg) => Self::Protocol(msg),
        }
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_u8(&mut self) -> Result<u8, DecodeStatus> {
        let b = *self.buf.get(self.pos).ok_or(DecodeStatus::Incomplete)?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], DecodeStatus> {
        if len > MAX_MSGPACK_LEN {
            return Err(DecodeStatus::Error(format!(
                "msgpack field length {len} exceeds cap"
            )));
        }
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| DecodeStatus::Error("length overflow".to_string()))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(DecodeStatus::Incomplete)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u16(&mut self) -> Result<u16, DecodeStatus> {
        let b = self.read_exact(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, DecodeStatus> {
        let b = self.read_exact(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, DecodeStatus> {
        let b = self.read_exact(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn decode_value(cur: &mut Cursor<'_>) -> Result<MsgValue, DecodeStatus> {
    let tag = cur.read_u8()?;
    match tag {
        0x00..=0x7f => Ok(MsgValue::Uint(u64::from(tag))),
        0xe0..=0xff => Ok(MsgValue::Int(i64::from(tag as i8))),
        0x80..=0x8f => decode_map(cur, usize::from(tag & 0x0f)),
        0x90..=0x9f => decode_array(cur, usize::from(tag & 0x0f)),
        0xa0..=0xbf => decode_str(cur, usize::from(tag & 0x1f)),
        0xc0 => Ok(MsgValue::Nil),
        0xc2 => Ok(MsgValue::Bool(false)),
        0xc3 => Ok(MsgValue::Bool(true)),
        0xc4 => {
            let len = usize::from(cur.read_u8()?);
            Ok(MsgValue::Bin(cur.read_exact(len)?.to_vec()))
        }
        0xc5 => {
            let len = usize::from(cur.read_u16()?);
            Ok(MsgValue::Bin(cur.read_exact(len)?.to_vec()))
        }
        0xc6 => {
            let len = cur.read_u32()? as usize;
            Ok(MsgValue::Bin(cur.read_exact(len)?.to_vec()))
        }
        0xca => {
            let b = cur.read_exact(4)?;
            Ok(MsgValue::Float(f64::from(f32::from_be_bytes([
                b[0], b[1], b[2], b[3],
            ]))))
        }
        0xcb => {
            let b = cur.read_exact(8)?;
            Ok(MsgValue::Float(f64::from_be_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ])))
        }
        0xcc => Ok(MsgValue::Uint(u64::from(cur.read_u8()?))),
        0xcd => Ok(MsgValue::Uint(u64::from(cur.read_u16()?))),
        0xce => Ok(MsgValue::Uint(u64::from(cur.read_u32()?))),
        0xcf => Ok(MsgValue::Uint(cur.read_u64()?)),
        0xd0 => Ok(MsgValue::Int(i64::from(cur.read_u8()? as i8))),
        0xd1 => Ok(MsgValue::Int(i64::from(cur.read_u16()? as i16))),
        0xd2 => Ok(MsgValue::Int(i64::from(cur.read_u32()? as i32))),
        0xd3 => Ok(MsgValue::Int(cur.read_u64()? as i64)),
        0xd4..=0xd8 => {
            let len = match tag {
                0xd4 => 1,
                0xd5 => 2,
                0xd6 => 4,
                0xd7 => 8,
                _ => 16,
            };
            let kind = cur.read_u8()? as i8;
            let data = cur.read_exact(len)?.to_vec();
            Ok(MsgValue::Ext(kind, data))
        }
        0xc7 => {
            let len = usize::from(cur.read_u8()?);
            let kind = cur.read_u8()? as i8;
            Ok(MsgValue::Ext(kind, cur.read_exact(len)?.to_vec()))
        }
        0xc8 => {
            let len = usize::from(cur.read_u16()?);
            let kind = cur.read_u8()? as i8;
            Ok(MsgValue::Ext(kind, cur.read_exact(len)?.to_vec()))
        }
        0xc9 => {
            let len = cur.read_u32()? as usize;
            let kind = cur.read_u8()? as i8;
            Ok(MsgValue::Ext(kind, cur.read_exact(len)?.to_vec()))
        }
        0xd9 => {
            let len = usize::from(cur.read_u8()?);
            decode_str(cur, len)
        }
        0xda => {
            let len = usize::from(cur.read_u16()?);
            decode_str(cur, len)
        }
        0xdb => {
            let len = cur.read_u32()? as usize;
            decode_str(cur, len)
        }
        0xdc => {
            let len = usize::from(cur.read_u16()?);
            decode_array(cur, len)
        }
        0xdd => {
            let len = cur.read_u32()? as usize;
            decode_array(cur, len)
        }
        0xde => {
            let len = usize::from(cur.read_u16()?);
            decode_map(cur, len)
        }
        0xdf => {
            let len = cur.read_u32()? as usize;
            decode_map(cur, len)
        }
        other => Err(DecodeStatus::Error(format!(
            "unsupported msgpack tag 0x{other:02x}"
        ))),
    }
}

fn decode_str(cur: &mut Cursor<'_>, len: usize) -> Result<MsgValue, DecodeStatus> {
    let raw = cur.read_exact(len)?;
    let s = String::from_utf8(raw.to_vec())
        .map_err(|e| DecodeStatus::Error(format!("invalid UTF-8 string: {e}")))?;
    Ok(MsgValue::Str(s))
}

fn decode_array(cur: &mut Cursor<'_>, len: usize) -> Result<MsgValue, DecodeStatus> {
    if len > 65_536 {
        return Err(DecodeStatus::Error("array length exceeds cap".to_string()));
    }
    let mut items = Vec::with_capacity(len);
    for _ in 0..len {
        items.push(decode_value(cur)?);
    }
    Ok(MsgValue::Array(items))
}

fn decode_map(cur: &mut Cursor<'_>, len: usize) -> Result<MsgValue, DecodeStatus> {
    if len > 65_536 {
        return Err(DecodeStatus::Error("map length exceeds cap".to_string()));
    }
    let mut entries = Vec::with_capacity(len);
    for _ in 0..len {
        let k = decode_value(cur)?;
        let v = decode_value(cur)?;
        entries.push((k, v));
    }
    Ok(MsgValue::Map(entries))
}

fn encode_uint(u: u64, out: &mut Vec<u8>) {
    if u <= 0x7f {
        out.push(u as u8);
    } else if u <= u64::from(u8::MAX) {
        out.push(0xcc);
        out.push(u as u8);
    } else if u <= u64::from(u16::MAX) {
        out.push(0xcd);
        out.extend_from_slice(&(u as u16).to_be_bytes());
    } else if u <= u64::from(u32::MAX) {
        out.push(0xce);
        out.extend_from_slice(&(u as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&u.to_be_bytes());
    }
}

fn encode_int(i: i64, out: &mut Vec<u8>) {
    if i >= 0 {
        encode_uint(i as u64, out);
    } else if i >= -32 {
        out.push((i as i8) as u8);
    } else if i >= i64::from(i8::MIN) {
        out.push(0xd0);
        out.push((i as i8) as u8);
    } else if i >= i64::from(i16::MIN) {
        out.push(0xd1);
        out.extend_from_slice(&(i as i16).to_be_bytes());
    } else if i >= i64::from(i32::MIN) {
        out.push(0xd2);
        out.extend_from_slice(&(i as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend_from_slice(&i.to_be_bytes());
    }
}

fn encode_str(bytes: &[u8], out: &mut Vec<u8>) {
    let len = bytes.len();
    if len <= 31 {
        out.push(0xa0 | (len as u8));
    } else if len <= usize::from(u8::MAX) {
        out.push(0xd9);
        out.push(len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xda);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdb);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(bytes);
}

fn encode_bin(bytes: &[u8], out: &mut Vec<u8>) {
    let len = bytes.len();
    if len <= usize::from(u8::MAX) {
        out.push(0xc4);
        out.push(len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xc5);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xc6);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(bytes);
}

fn encode_array_header(len: usize, out: &mut Vec<u8>) {
    if len <= 15 {
        out.push(0x90 | (len as u8));
    } else if len <= usize::from(u16::MAX) {
        out.push(0xdc);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdd);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn encode_map_header(len: usize, out: &mut Vec<u8>) {
    if len <= 15 {
        out.push(0x80 | (len as u8));
    } else if len <= usize::from(u16::MAX) {
        out.push(0xde);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdf);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn encode_ext(kind: i8, data: &[u8], out: &mut Vec<u8>) {
    let len = data.len();
    if len <= usize::from(u8::MAX) {
        out.push(0xc7);
        out.push(len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xc8);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xc9);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.push(kind as u8);
    out.extend_from_slice(data);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msgpack_rpc_frame_roundtrips() -> Result<(), Box<dyn std::error::Error>> {
        let frame = MsgValue::Array(vec![
            MsgValue::Uint(0),
            MsgValue::Uint(42),
            MsgValue::Str("nvim_exec_lua".to_string()),
            MsgValue::Array(vec![
                MsgValue::Str("return ...".to_string()),
                MsgValue::Map(vec![
                    (MsgValue::Str("line".to_string()), MsgValue::Uint(12)),
                    (MsgValue::Str("neg".to_string()), MsgValue::Int(-12)),
                    (MsgValue::Str("ok".to_string()), MsgValue::Bool(true)),
                ]),
            ]),
        ]);

        let mut buf = Vec::new();
        frame.encode(&mut buf);
        let (decoded, consumed) = MsgValue::decode(&buf).map_err(NvimBridgeError::from)?;
        assert_eq!(consumed, buf.len());
        assert_eq!(decoded, frame);

        assert_eq!(
            MsgValue::decode(&buf[..buf.len() - 1]),
            Err(DecodeStatus::Incomplete)
        );
        Ok(())
    }
}
