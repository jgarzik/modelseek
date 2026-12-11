//! Minimal std-only TCP -> Unix Domain Socket bidirectional forwarder.
//!
//! Runs inside `--network none` agent sandboxes so OpenCode can talk to
//! `http://127.0.0.1:18080/v1` while the container's sole egress is the
//! bind-mounted `/run/ms/proxy.sock` handled by `msd`.

use std::env;
use std::io;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process;
use std::thread;

fn relay_pair(tcp: TcpStream, uds: UnixStream) {
    let _ = tcp.set_nodelay(true);
    let Ok(mut tcp_r) = tcp.try_clone() else {
        return;
    };
    let mut tcp_w = tcp;
    let Ok(mut uds_r) = uds.try_clone() else {
        return;
    };
    let mut uds_w = uds;

    let t1 = thread::spawn(move || {
        let _ = io::copy(&mut tcp_r, &mut uds_w);
        let _ = uds_w.shutdown(Shutdown::Write);
    });
    let t2 = thread::spawn(move || {
        let _ = io::copy(&mut uds_r, &mut tcp_w);
        let _ = tcp_w.shutdown(Shutdown::Write);
    });

    let _ = t1.join();
    let _ = t2.join();
}

pub fn serve(listen_addr: &str, uds_path: PathBuf) -> io::Result<()> {
    let listener = TcpListener::bind(listen_addr)?;
    for incoming in listener.incoming() {
        match incoming {
            Ok(tcp) => {
                let target = uds_path.clone();
                thread::spawn(move || match UnixStream::connect(&target) {
                    Ok(uds) => relay_pair(tcp, uds),
                    Err(err) => {
                        eprintln!(
                            "ms-bridge: failed to connect to {}: {err}",
                            target.display()
                        );
                        let _ = tcp.shutdown(Shutdown::Both);
                    }
                });
            }
            Err(err) => {
                eprintln!("ms-bridge: accept error: {err}");
            }
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: {} <listen_ip:port> <unix_socket_path>", args[0]);
        process::exit(2);
    }
    let listen_addr = &args[1];
    let uds_path = PathBuf::from(&args[2]);
    if let Err(err) = serve(listen_addr, uds_path) {
        eprintln!("ms-bridge: fatal: {err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn relays_bidirectional_bytes_over_uds() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sock_path = env::temp_dir().join(format!("ms-bridge-test-{nanos}.sock"));
        let _ = std::fs::remove_file(&sock_path);

        let uds_listener = UnixListener::bind(&sock_path).expect("bind uds");
        let uds_handle = thread::spawn(move || {
            let (mut stream, _) = uds_listener.accept().expect("accept uds");
            let mut buf = [0u8; 64];
            let n = stream.read(&mut buf).expect("read uds");
            assert_eq!(&buf[..n], b"hello-proxy");
            stream.write_all(b"hello-sandbox").expect("write uds");
            let _ = stream.shutdown(Shutdown::Both);
        });

        let tcp_listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral tcp");
        let addr = tcp_listener.local_addr().expect("local addr");
        let sock_clone = sock_path.clone();
        let bridge_handle = thread::spawn(move || {
            let (tcp, _) = tcp_listener.accept().expect("accept tcp");
            let uds = UnixStream::connect(&sock_clone).expect("connect uds");
            relay_pair(tcp, uds);
        });

        let mut client = TcpStream::connect(addr).expect("connect tcp");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(b"hello-proxy").expect("write tcp");
        client.shutdown(Shutdown::Write).expect("shutdown write");

        let mut resp = Vec::new();
        client.read_to_end(&mut resp).expect("read tcp");
        assert_eq!(resp, b"hello-sandbox");

        bridge_handle.join().expect("bridge join");
        uds_handle.join().expect("uds join");
        let _ = std::fs::remove_file(&sock_path);
    }
}
