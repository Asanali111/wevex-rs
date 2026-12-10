//! HTTP client for the daemon's local JSON API.

use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::Value;

pub struct Client {
    addr: String,
    agent: ureq::Agent,
    timeout: Duration,
}

impl Client {
    pub fn new(addr: &str, timeout: Duration) -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            // Local daemon: never go through HTTP(S)_PROXY.
            .proxy(None)
            .http_status_as_error(false)
            .build();
        Self {
            addr: addr.to_string(),
            agent: config.into(),
            timeout,
        }
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    fn read(mut resp: ureq::http::Response<ureq::Body>) -> Result<Value, String> {
        let status = resp.status();
        let body: Value = resp
            .body_mut()
            .read_json()
            .map_err(|e| format!("bad reply from daemon: {e}"))?;
        if status.is_success() {
            Ok(body)
        } else {
            Err(body["error"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("daemon answered {status}")))
        }
    }

    /// The daemon's `/health`, if a wevex daemon answers.
    pub fn health(&self) -> Result<Value, String> {
        let resp = self
            .agent
            .get(&self.url("/health"))
            .header("x-wevex", "1")
            .call()
            .map_err(|e| format!("wevex is not running ({e}); start it with `wevex up`"))?;
        let v = Self::read(resp)?;
        if v["name"] == "wevex" {
            Ok(v)
        } else {
            Err("another program answers on the wevex port".into())
        }
    }

    pub fn post(&self, path: &str, body: &Value) -> Result<Value, String> {
        let resp = self
            .agent
            .post(&self.url(path))
            .header("x-wevex", "1")
            .send_json(body)
            .map_err(|e| format!("wevex is not running ({e}); start it with `wevex up`"))?;
        Self::read(resp)
    }

    /// Whether anything accepts connections on the address.
    pub fn port_open(&self) -> bool {
        self.addr
            .to_socket_addrs()
            .ok()
            .and_then(|mut a| a.next())
            .is_some_and(|a| {
                TcpStream::connect_timeout(&a, self.timeout.min(Duration::from_secs(1))).is_ok()
            })
    }
}
