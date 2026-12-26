use crate::error::{BenchError, Result};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

pub const MAX_HTTP_HEADER_LINES: usize = 128;
pub const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

fn validate_no_ctrl_or_ws(value: &str, field: &str, url: &str) -> Result<()> {
    if value.is_empty() {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: format!("HTTP {field} cannot be empty"),
        });
    }
    if value.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || value.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: format!(
                "HTTP {field} contains prohibited control character or whitespace (CRLF protection)"
            ),
        });
    }
    Ok(())
}

pub fn http_get_json(url: &str, accept: Option<&str>) -> Result<Value> {
    validate_no_ctrl_or_ws(url, "URL", url)?;
    if let Some(acc) = accept {
        validate_no_ctrl_or_ws(acc, "Accept header", url)?;
    }

    #[cfg(feature = "tls")]
    {
        if url.starts_with("https://") {
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(10))
                .timeout_read(Duration::from_secs(60))
                .build();
            let mut req = agent.get(url);
            if let Some(acc) = accept {
                req = req.set("Accept", acc);
            }
            let resp = req.call().map_err(|e| BenchError::Http {
                url: url.to_string(),
                message: e.to_string(),
            })?;
            let raw = read_capped_reader(resp.into_reader(), url)?;
            return serde_json::from_str(&raw).map_err(|source| BenchError::Json {
                context: url.to_string(),
                source,
            });
        }
    }
    tcp_http_json("GET", url, accept, None)
}

pub fn http_post_json(url: &str, payload: &Value) -> Result<Value> {
    validate_no_ctrl_or_ws(url, "URL", url)?;
    let body = serde_json::to_string(payload).map_err(|source| BenchError::Json {
        context: format!("POST payload for {url}"),
        source,
    })?;

    #[cfg(feature = "tls")]
    {
        if url.starts_with("https://") {
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(10))
                .timeout_read(Duration::from_secs(300))
                .build();
            let resp = agent
                .post(url)
                .set("Content-Type", "application/json")
                .send_string(&body)
                .map_err(|e| BenchError::Http {
                    url: url.to_string(),
                    message: e.to_string(),
                })?;
            let raw = read_capped_reader(resp.into_reader(), url)?;
            return serde_json::from_str(&raw).map_err(|source| BenchError::Json {
                context: url.to_string(),
                source,
            });
        }
    }
    tcp_http_json("POST", url, Some("application/json"), Some(&body))
}

#[cfg(feature = "tls")]
fn read_capped_reader<R: Read>(mut reader: R, url: &str) -> Result<String> {
    let mut buf = Vec::new();
    reader
        .by_ref()
        .take((MAX_HTTP_BODY_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|e| BenchError::Http {
            url: url.to_string(),
            message: e.to_string(),
        })?;
    if buf.len() > MAX_HTTP_BODY_BYTES {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: format!(
                "HTTP response body exceeds {} byte (16 MiB) safety cap",
                MAX_HTTP_BODY_BYTES
            ),
        });
    }
    String::from_utf8(buf).map_err(|e| BenchError::Http {
        url: url.to_string(),
        message: format!("Invalid UTF-8 in HTTP response body: {e}"),
    })
}

/// Pure-std HTTP/1.1 client for local `http://` endpoints (e.g. Ollama `127.0.0.1:11434`).
pub fn tcp_http_json(
    method: &str,
    url: &str,
    accept: Option<&str>,
    body: Option<&str>,
) -> Result<Value> {
    if method.is_empty() || !method.bytes().all(|b| b.is_ascii_uppercase()) {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: format!("Invalid HTTP method '{method}'"),
        });
    }
    validate_no_ctrl_or_ws(url, "URL", url)?;
    let accept_val = accept.unwrap_or("application/json");
    validate_no_ctrl_or_ws(accept_val, "header value", url)?;

    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| BenchError::Http {
            url: url.to_string(),
            message: "HTTPS requires Cargo feature 'tls' (enabled by default)".to_string(),
        })?;

    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    validate_no_ctrl_or_ws(host_port, "host", url)?;
    validate_no_ctrl_or_ws(path, "path", url)?;

    let addr_str = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let sock_addr = addr_str
        .to_socket_addrs()
        .map_err(|e| BenchError::Http {
            url: url.to_string(),
            message: format!("DNS/address resolution failed for '{addr_str}': {e}"),
        })?
        .next()
        .ok_or_else(|| BenchError::Http {
            url: url.to_string(),
            message: format!("No socket address resolved for '{addr_str}'"),
        })?;

    let mut stream =
        TcpStream::connect_timeout(&sock_addr, Duration::from_secs(10)).map_err(|e| {
            BenchError::Http {
                url: url.to_string(),
                message: e.to_string(),
            }
        })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req_buf = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nAccept: {accept_val}\r\nConnection: close\r\n"
    );
    if body.is_some() {
        req_buf.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body_bytes.len()
        ));
    }
    req_buf.push_str("\r\n");

    stream
        .write_all(req_buf.as_bytes())
        .and_then(|()| {
            if !body_bytes.is_empty() {
                stream.write_all(body_bytes)
            } else {
                Ok(())
            }
        })
        .and_then(|()| stream.flush())
        .map_err(|e| BenchError::Http {
            url: url.to_string(),
            message: e.to_string(),
        })?;

    let mut reader = BufReader::new(stream);
    let status_line = read_bounded_line(
        &mut reader,
        MAX_HTTP_HEADER_LINE_BYTES,
        url,
        "HTTP status line",
    )?;
    if status_line.is_empty() {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: "Empty HTTP status line from peer".to_string(),
        });
    }

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;
    let mut header_lines = 0usize;
    loop {
        let line = read_bounded_line(
            &mut reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            url,
            "HTTP response header",
        )?;
        if line.is_empty() || line == "\r\n" || line == "\n" {
            break;
        }
        header_lines += 1;
        if header_lines > MAX_HTTP_HEADER_LINES {
            return Err(BenchError::Http {
                url: url.to_string(),
                message: format!(
                    "HTTP response exceeds maximum header count ({MAX_HTTP_HEADER_LINES})"
                ),
            });
        }
        if let Some((k, v)) = line.split_once(':') {
            let key_lc = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if key_lc == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if key_lc == "content-length" {
                let parsed_u64 = val.parse::<u64>().map_err(|e| BenchError::Http {
                    url: url.to_string(),
                    message: format!("Invalid Content-Length header '{val}': {e}"),
                })?;
                if parsed_u64 > MAX_HTTP_BODY_BYTES as u64 {
                    return Err(BenchError::Http {
                        url: url.to_string(),
                        message: format!(
                            "HTTP Content-Length ({parsed_u64}) exceeds {} byte (16 MiB) safety cap",
                            MAX_HTTP_BODY_BYTES
                        ),
                    });
                }
                let parsed = parsed_u64 as usize;
                if let Some(prev) = content_length {
                    if prev != parsed {
                        return Err(BenchError::Http {
                            url: url.to_string(),
                            message: format!(
                                "Conflicting Content-Length headers ({prev} vs {parsed})"
                            ),
                        });
                    }
                }
                content_length = Some(parsed);
            }
        }
    }

    let resp_bytes = if is_chunked {
        read_chunked_body(&mut reader, url)?
    } else if let Some(len) = content_length {
        let mut buf = Vec::with_capacity(len.min(64 * 1024));
        reader
            .by_ref()
            .take(len as u64)
            .read_to_end(&mut buf)
            .map_err(|e| BenchError::Http {
                url: url.to_string(),
                message: e.to_string(),
            })?;
        if buf.len() != len {
            return Err(BenchError::Http {
                url: url.to_string(),
                message: format!(
                    "Unexpected EOF reading HTTP body: expected {len} bytes, got {}",
                    buf.len()
                ),
            });
        }
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take((MAX_HTTP_BODY_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|e| BenchError::Http {
                url: url.to_string(),
                message: e.to_string(),
            })?;
        if buf.len() > MAX_HTTP_BODY_BYTES {
            return Err(BenchError::Http {
                url: url.to_string(),
                message: format!(
                    "HTTP response body exceeds {} byte (16 MiB) safety cap",
                    MAX_HTTP_BODY_BYTES
                ),
            });
        }
        buf
    };

    let resp_str = String::from_utf8_lossy(&resp_bytes);
    if !(200..300).contains(&status_code) {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: format!("HTTP {status_code}: {}", resp_str.trim()),
        });
    }

    serde_json::from_str(&resp_str).map_err(|source| BenchError::Json {
        context: url.to_string(),
        source,
    })
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    url: &str,
    context: &str,
) -> Result<String> {
    let mut buf = Vec::with_capacity(128);
    let n = reader
        .by_ref()
        .take((max_bytes as u64) + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|e| BenchError::Http {
            url: url.to_string(),
            message: format!("Failed reading {context}: {e}"),
        })?;
    if n > max_bytes || (buf.len() == max_bytes && !buf.ends_with(b"\n")) {
        return Err(BenchError::Http {
            url: url.to_string(),
            message: format!("{context} exceeds {max_bytes}-byte line limit"),
        });
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_chunked_body<R: BufRead>(reader: &mut R, url: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let size_line = read_bounded_line(
            reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            url,
            "HTTP chunk size line",
        )?;
        if size_line.is_empty() {
            return Err(BenchError::Http {
                url: url.to_string(),
                message: "Unexpected EOF before terminating 0-byte chunk".to_string(),
            });
        }
        let trimmed = size_line.trim().split(';').next().unwrap_or("");
        let chunk_len = usize::from_str_radix(trimmed, 16).map_err(|e| BenchError::Http {
            url: url.to_string(),
            message: format!("Invalid chunk size '{trimmed}': {e}"),
        })?;
        if chunk_len == 0 {
            break;
        }
        let new_total = out
            .len()
            .checked_add(chunk_len)
            .filter(|&tot| tot <= MAX_HTTP_BODY_BYTES)
            .ok_or_else(|| BenchError::Http {
                url: url.to_string(),
                message: format!(
                    "Chunked HTTP response exceeds {} byte (16 MiB) safety cap",
                    MAX_HTTP_BODY_BYTES
                ),
            })?;
        out.reserve(chunk_len.min(64 * 1024));
        reader
            .by_ref()
            .take(chunk_len as u64)
            .read_to_end(&mut out)
            .map_err(|e| BenchError::Http {
                url: url.to_string(),
                message: e.to_string(),
            })?;
        if out.len() != new_total {
            return Err(BenchError::Http {
                url: url.to_string(),
                message: format!("Unexpected EOF inside HTTP chunk (expected {chunk_len} bytes)"),
            });
        }
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| BenchError::Http {
            url: url.to_string(),
            message: format!("Missing CRLF terminator after chunk data: {e}"),
        })?;
    }
    Ok(out)
}
