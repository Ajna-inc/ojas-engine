//! A small WebSocket (RFC 6455) server side over any byte stream: the opening
//! handshake, frames read with their masks removed and fragments joined, and frames
//! written. Control frames (ping, pong, close) may arrive between the fragments of
//! a message and are handed on as they come.

use base64::Engine as _;
use std::io::{self, Read};

/// The longest message accepted, bytes. A second of 48 kHz audio is under 100 KB.
pub(crate) const MAX_MESSAGE: usize = 8 << 20;

const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// SHA-1 of `data`, the one use of it being the handshake's accept key.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// The `Sec-WebSocket-Accept` value answering a client's key.
pub(crate) fn accept_key(key: &str) -> String {
    base64::engine::general_purpose::STANDARD.encode(sha1(format!("{}{GUID}", key.trim()).as_bytes()))
}

/// The response that switches the connection to WebSocket.
pub(crate) fn handshake_response(key: &str) -> Vec<u8> {
    format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
        accept_key(key)).into_bytes()
}

pub(crate) const TEXT: u8 = 0x1;
pub(crate) const BINARY: u8 = 0x2;
pub(crate) const CLOSE: u8 = 0x8;
pub(crate) const PING: u8 = 0x9;
pub(crate) const PONG: u8 = 0xA;

/// One frame as the server sends it: final, unmasked.
pub(crate) fn frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(payload.len() + 10);
    f.push(0x80 | opcode);
    match payload.len() {
        n if n < 126 => f.push(n as u8),
        n if n <= 0xFFFF => {
            f.push(126);
            f.extend_from_slice(&(n as u16).to_be_bytes());
        }
        n => {
            f.push(127);
            f.extend_from_slice(&(n as u64).to_be_bytes());
        }
    }
    f.extend_from_slice(payload);
    f
}

/// A close frame with a status code.
pub(crate) fn close_frame(code: u16) -> Vec<u8> {
    frame(CLOSE, &code.to_be_bytes())
}

#[derive(Debug, PartialEq)]
pub(crate) enum Msg {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    /// The peer's close, with its status code when it sent one.
    Close(Option<u16>),
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Reads messages from a client.
pub(crate) struct Reader<R: Read> {
    inner: R,
    /// The opcode and bytes so far of a fragmented message.
    partial: Option<(u8, Vec<u8>)>,
}

impl<R: Read> Reader<R> {
    pub(crate) fn new(inner: R) -> Reader<R> {
        Reader { inner, partial: None }
    }

    /// The next message, whole. A clean end of stream is `Close(None)`.
    pub(crate) fn next(&mut self) -> io::Result<Msg> {
        loop {
            let mut head = [0u8; 2];
            match self.inner.read_exact(&mut head) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(Msg::Close(None)),
                Err(e) => return Err(e),
            }
            let (fin, rsv, op) = (head[0] & 0x80 != 0, head[0] & 0x70, head[0] & 0x0F);
            if rsv != 0 {
                return Err(bad("reserved bits set"));
            }
            if head[1] & 0x80 == 0 {
                return Err(bad("a client frame must be masked"));
            }
            let len = match head[1] & 0x7F {
                126 => {
                    let mut b = [0u8; 2];
                    self.inner.read_exact(&mut b)?;
                    u16::from_be_bytes(b) as usize
                }
                127 => {
                    let mut b = [0u8; 8];
                    self.inner.read_exact(&mut b)?;
                    usize::try_from(u64::from_be_bytes(b)).map_err(|_| bad("frame too long"))?
                }
                n => n as usize,
            };
            let control = op & 0x8 != 0;
            if control && (!fin || len > 125) {
                return Err(bad("a control frame is whole and at most 125 bytes"));
            }
            if len > MAX_MESSAGE || self.partial.as_ref().is_some_and(|(_, p)| p.len() + len > MAX_MESSAGE) {
                return Err(bad("message too long"));
            }
            let mut mask = [0u8; 4];
            self.inner.read_exact(&mut mask)?;
            let mut payload = vec![0u8; len];
            self.inner.read_exact(&mut payload)?;
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mask[i & 3];
            }
            match op {
                PING => return Ok(Msg::Ping(payload)),
                PONG => return Ok(Msg::Pong(payload)),
                CLOSE => return Ok(Msg::Close(payload.get(..2).map(|c| u16::from_be_bytes([c[0], c[1]])))),
                0x0 => {
                    let Some((first, buf)) = self.partial.as_mut() else { return Err(bad("a continuation with nothing to continue")) };
                    buf.extend_from_slice(&payload);
                    if fin {
                        let (first, buf) = (*first, std::mem::take(buf));
                        self.partial = None;
                        return finish(first, buf);
                    }
                }
                TEXT | BINARY => {
                    if self.partial.is_some() {
                        return Err(bad("a new message began inside a fragmented one"));
                    }
                    if fin {
                        return finish(op, payload);
                    }
                    self.partial = Some((op, payload));
                }
                _ => return Err(bad("unknown opcode")),
            }
        }
    }
}

fn finish(op: u8, bytes: Vec<u8>) -> io::Result<Msg> {
    if op == TEXT {
        String::from_utf8(bytes).map(Msg::Text).map_err(|_| bad("text that is not UTF-8"))
    } else {
        Ok(Msg::Binary(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A client frame: masked, with the given final bit.
    fn client(fin: bool, op: u8, payload: &[u8]) -> Vec<u8> {
        let mask = [0x37, 0xfa, 0x21, 0x3d];
        let mut f = vec![if fin { 0x80 } else { 0 } | op];
        match payload.len() {
            n if n < 126 => f.push(0x80 | n as u8),
            n if n <= 0xFFFF => {
                f.push(0x80 | 126);
                f.extend_from_slice(&(n as u16).to_be_bytes());
            }
            n => {
                f.push(0x80 | 127);
                f.extend_from_slice(&(n as u64).to_be_bytes());
            }
        }
        f.extend_from_slice(&mask);
        f.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i & 3]));
        f
    }

    fn read_all(bytes: Vec<u8>) -> Vec<io::Result<Msg>> {
        let mut r = Reader::new(&bytes[..]);
        let mut out = vec![];
        loop {
            let m = r.next();
            let end = matches!(m, Ok(Msg::Close(_)) | Err(_));
            out.push(m);
            if end {
                return out;
            }
        }
    }

    #[test]
    fn sha1_matches_the_standard_vectors() {
        let hex = |d: [u8; 20]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(sha1(&[b'a'; 1000])), "291e9a6c66994949b57ba5e650361e98fc36b1ba");
    }

    #[test]
    fn the_handshake_key_is_the_one_in_the_rfc() {
        assert_eq!(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
        let r = String::from_utf8(handshake_response("dGhlIHNhbXBsZSBub25jZQ==")).unwrap();
        assert!(r.starts_with("HTTP/1.1 101") && r.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") && r.ends_with("\r\n\r\n"));
    }

    #[test]
    fn a_masked_frame_comes_out_unmasked() {
        let m = read_all([client(true, TEXT, b"hello"), client(true, BINARY, &[1, 2, 3])].concat());
        assert_eq!(m[0].as_ref().unwrap(), &Msg::Text("hello".into()));
        assert_eq!(m[1].as_ref().unwrap(), &Msg::Binary(vec![1, 2, 3]));
        assert_eq!(m[2].as_ref().unwrap(), &Msg::Close(None));
    }

    #[test]
    fn lengths_of_every_class_round_trip() {
        for n in [0usize, 125, 126, 300, 65535, 65536, 70000] {
            let payload: Vec<u8> = (0..n).map(|i| (i * 7) as u8).collect();
            let m = read_all(client(true, BINARY, &payload));
            assert_eq!(m[0].as_ref().unwrap(), &Msg::Binary(payload), "length {n}");
            let sent = frame(BINARY, &vec![9u8; n]);
            let head = match n { 0..=125 => 2, 126..=65535 => 4, _ => 10 };
            assert_eq!(sent.len(), n + head);
            assert_eq!(sent[0], 0x82);
        }
    }

    #[test]
    fn fragments_are_joined_and_control_frames_pass_between_them() {
        let bytes = [
            client(false, TEXT, b"hel"),
            client(true, PING, b"p"),
            client(false, 0, b"lo "),
            client(true, 0, b"world"),
        ].concat();
        let m = read_all(bytes);
        assert_eq!(m[0].as_ref().unwrap(), &Msg::Ping(b"p".to_vec()));
        assert_eq!(m[1].as_ref().unwrap(), &Msg::Text("hello world".into()));
    }

    #[test]
    fn ping_pong_and_close_carry_their_payloads() {
        let m = read_all([client(true, PING, b"abc"), client(true, PONG, b"x"), client(true, CLOSE, &1000u16.to_be_bytes())].concat());
        assert_eq!(m[0].as_ref().unwrap(), &Msg::Ping(b"abc".to_vec()));
        assert_eq!(m[1].as_ref().unwrap(), &Msg::Pong(b"x".to_vec()));
        assert_eq!(m[2].as_ref().unwrap(), &Msg::Close(Some(1000)));
        assert_eq!(close_frame(1000), vec![0x88, 2, 0x03, 0xE8]);
        assert_eq!(frame(PONG, b"abc"), vec![0x8A, 3, b'a', b'b', b'c']);
    }

    #[test]
    fn protocol_violations_are_refused() {
        // unmasked
        assert!(read_all(frame(TEXT, b"hi"))[0].is_err());
        // a continuation with nothing before it
        assert!(read_all(client(true, 0, b"x"))[0].is_err());
        // a new message inside a fragmented one
        assert!(read_all([client(false, TEXT, b"a"), client(true, TEXT, b"b")].concat())[0].is_err());
        // a fragmented control frame
        assert!(read_all(client(false, PING, b"a"))[0].is_err());
        // text that is not UTF-8
        assert!(read_all(client(true, TEXT, &[0xff, 0xfe]))[0].is_err());
        // reserved bits
        let mut f = client(true, TEXT, b"x");
        f[0] |= 0x40;
        assert!(read_all(f)[0].is_err());
        // a length past the limit is refused before it is read
        let mut huge = vec![0x82, 0x80 | 127];
        huge.extend_from_slice(&((MAX_MESSAGE as u64) + 1).to_be_bytes());
        assert!(read_all(huge)[0].is_err());
    }

    #[test]
    fn a_stream_cut_inside_a_frame_is_an_error_and_at_a_boundary_a_close() {
        let whole = client(true, TEXT, b"hello");
        assert!(read_all(whole[..whole.len() - 2].to_vec())[0].is_err());
        assert_eq!(read_all(vec![])[0].as_ref().unwrap(), &Msg::Close(None));
    }
}
