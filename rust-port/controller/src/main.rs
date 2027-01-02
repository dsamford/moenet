#![forbid(unsafe_code)]

//! moenet's network controller. Workers dial out, the coordinator has the one
//! open port, and its owner decides who joins. See README.md.
mod class;
#[path = "../../class_bounds.rs"]
mod class_rules;
mod client;
mod crypto;
mod door;
mod farewell;
mod former;
mod keep;
#[cfg(any(windows, test))]
mod framed;
mod limit;
mod inventory;
mod link;
mod mac;
mod modules;
mod offer;
mod peer_link;
#[path = "../../peer_bounds.rs"]
mod peer_rules;
mod peers;
mod plan;
mod platform;
mod report;
#[path = "../../report_bounds.rs"]
mod report_rules;
#[path = "../../enrolment_bounds.rs"]
mod rules;
mod selftest;
mod server;
mod share;
#[path = "../../share_bounds.rs"]
mod share_rules;
mod share_files;
mod session;
mod speed;
#[path = "../../session_bounds.rs"]
mod session_rules;
mod state;
mod times;
mod tls;
mod wire;

use serde_json::json;
use std::{collections::HashMap, path::PathBuf, time::Duration};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

/// Trying again can't help.
#[derive(Debug)]
pub struct Final(pub String);

impl std::fmt::Display for Final {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Final {}

const USAGE: &str = "\
On the coordinator:
  moenet-net serve   --state DIR --listen IP:PORT [--upgrade no]
  moenet-net enrol   --state DIR [--minutes 10]
  moenet-net list    --state DIR
  moenet-net approve --state DIR --worker CODE
  moenet-net deny    --state DIR --worker CODE
  moenet-net revoke  --state DIR --worker CODE
  moenet-net why     --state DIR --worker CODE
  moenet-net direct  --state DIR --workers CODE,CODE[,...]
  moenet-net stop    --state DIR
  moenet-net session --state DIR --plan SESSION.json
  moenet-net share   --state DIR --dir DIR --model MODEL --workers all|CODE,... [--parts PARTS] [--max-mbps N] [--during-sessions yes]
    lets these workers fetch these files until the coordinator stops, or until
  moenet-net unshare --state DIR
  moenet-net links   --state DIR      (also on a worker, and to change the owner's rules)
  moenet-net report  --state DIR      (also on a worker)
On a worker:
  moenet-net join --state DIR --server HOST:PORT --pin SHA256 [--name NAME] [--devices Vulkan0,Vulkan1]
  moenet-net work --state DIR --exe FILE --exe-sha256 SHA256 --plan FILE --plan-sha256 SHA256 [--once yes]
  moenet-net work --state DIR --offer OFFER.json [--once yes]
    both with [--direct no|internet|home] [--direct-address HOST:PORT [--direct-listen PORT]]
    both with [--share DIR --share-model MODEL [--share-parts PARTS] [--share-max-mbps N] [--share-during-sessions yes]]
    which lets the coordinator's owner fetch these files while this program runs
  moenet-net selftest --state DIR --offer OFFER.json   (`work` does it by itself)
    tests and measures the cards
  moenet-net cards --engine FILE [--model FILE --write OFFER.json]
    lists this computer's cards, and writes a file for --offer with all of them
On either side:
  moenet-net fetch --state DIR --model MODEL --to DIR [--parts PARTS] [--during-sessions yes] [--verify yes]
    gets model files from the coordinator. On the coordinator add --worker CODE
    to get them from a worker. The same command goes on after an interruption.
  moenet-net layout --dir DIR --files NAME,NAME[,...]
    writes the list of files for a model of your own
  MODEL is mxfp4, mxfp4-q8, flash, or the SHA-256 of a list of files.
  PARTS is all, or a list such as spine,mtp,1-12,tail.
For the engine:
  moenet-net LINK.json";

struct Flags(HashMap<String, String>);

impl Flags {
    fn parse(args: &[String], allowed: &[&str]) -> Result<Self> {
        let mut all = HashMap::new();
        for pair in args.chunks(2) {
            let (Some(k), Some(v)) = (pair[0].strip_prefix("--"), pair.get(1)) else {
                return Err(USAGE.into());
            };
            if !allowed.contains(&k) || all.insert(k.to_string(), v.clone()).is_some() {
                return Err(format!("unexpected --{k}\n{USAGE}").into());
            }
        }
        Ok(Self(all))
    }

    fn take(&mut self, k: &str) -> Result<String> {
        self.0.remove(k).ok_or_else(|| format!("--{k} is missing\n{USAGE}").into())
    }

    fn yes(&mut self, k: &str) -> bool {
        self.take(k).is_ok_and(|v| v == "yes")
    }

    /// What the owner shares. On a worker these flags begin with `share-`.
    fn shares(&mut self, own: &str) -> Result<share::Options> {
        let name = |k: &str| if own.is_empty() { k.into() } else { format!("{own}-{k}") };
        Ok(share::Options {
            dir: self.path(if own.is_empty() { "dir" } else { own })?,
            model: self.take(&name("model"))?,
            parts: self.take(&name("parts")).unwrap_or_else(|_| "all".into()),
            mbps: match self.take(&name("max-mbps")) {
                Ok(n) => Some(n.parse().map_err(|_| "expected a whole number of Mbit/s")?),
                Err(_) => None,
            },
            during: self.yes(&name("during-sessions")),
        })
    }

    fn path(&mut self, k: &str) -> Result<PathBuf> {
        Ok(std::path::absolute(self.take(k)?)?)
    }

    fn address(&mut self, k: &str) -> Result<wire::Address> {
        let s = self.take(k)?;
        let (host, port) = s.rsplit_once(':').ok_or("expected HOST:PORT")?;
        let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
        Ok(wire::Address { host: host.into(), port: port.parse().map_err(|_| "expected HOST:PORT")? })
    }
}

/// Becomes true when the owner stops this program.
fn stopping() -> tokio::sync::watch::Receiver<bool> {
    let (tx, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        platform::stopped().await;
        let _ = tx.send(true);
        // A closed channel would end the waits early.
        std::future::pending::<()>().await
    });
    rx
}

async fn run(args: Vec<String>) -> Result<()> {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    match command.as_str() {
        "serve" => {
            let mut f = Flags::parse(rest, &["state", "listen", "upgrade"])?;
            let options = server::Options {
                state: f.path("state")?,
                listen: f.address("listen")?,
                ttl: Duration::from_secs(300),
                upgrade: match f.0.remove("upgrade").as_deref() {
                    Some("no") => false,
                    Some("yes") | None => true,
                    _ => return Err(USAGE.into()),
                },
            };
            server::serve(options, |_| ()).await
        }
        "list" | "stop" => {
            let state = Flags::parse(rest, &["state"])?.path("state")?;
            let (_, v) = link::call(&state, json!({"command": command})).await?;
            match v.as_str() {
                Some(s) => println!("{s}"),
                None => println!("{}", serde_json::to_string_pretty(&v)?),
            }
            Ok(())
        }
        "enrol" => {
            let mut f = Flags::parse(rest, &["state", "minutes"])?;
            let minutes = f.take("minutes").unwrap_or_else(|_| "10".into());
            let minutes: u64 = minutes.parse().map_err(|_| "expected a number of minutes")?;
            let (_, v) = link::call(&f.path("state")?, json!({"command": command, "minutes": minutes})).await?;
            println!("{}", v.as_str().unwrap_or_default());
            Ok(())
        }
        "approve" | "deny" | "revoke" => {
            let mut f = Flags::parse(rest, &["state", "worker"])?;
            let message = json!({"command": command, "id": f.take("worker")?});
            let (_, v) = link::call(&f.path("state")?, message).await?;
            println!("{}", v.as_str().unwrap_or_default());
            Ok(())
        }
        "why" => {
            let mut f = Flags::parse(rest, &["state", "worker"])?;
            let message = json!({"command": "module", "module": farewell::NAME, "body": {"id": f.take("worker")?}});
            let (_, v) = link::call(&f.path("state")?, message).await?;
            println!("{}", v.as_str().unwrap_or_default());
            Ok(())
        }
        "links" => {
            let allowed: Vec<_> = class::FLAGS.into_iter().chain(["state"]).collect();
            let mut f = Flags::parse(rest, &allowed)?;
            let state = f.path("state")?;
            println!("{}", serde_json::to_string_pretty(&class::change(&state, &f.0)?)?);
            // Only a running coordinator knows its workers' links.
            let message = json!({"command": "module", "module": class::NAME, "body": {}});
            if let Ok((_, v)) = link::call(&state, message).await {
                println!("{}", serde_json::to_string_pretty(&v)?);
            }
            Ok(())
        }
        "direct" => {
            let mut f = Flags::parse(rest, &["state", "workers"])?;
            println!("{}", peers::try_out(&f.path("state")?, &f.take("workers")?).await?);
            Ok(())
        }
        "share" => {
            let mut f = Flags::parse(rest, &["state", "dir", "model", "workers", "parts", "max-mbps", "during-sessions"])?;
            let o = f.shares("")?;
            println!("{}", share::share(&f.path("state")?, Some((o, f.take("workers")?))).await?);
            Ok(())
        }
        "unshare" => {
            println!("{}", share::share(&Flags::parse(rest, &["state"])?.path("state")?, None).await?);
            Ok(())
        }
        "fetch" => {
            let mut f = Flags::parse(rest, &["state", "worker", "model", "parts", "to", "during-sessions", "verify"])?;
            let fetch = share::Fetch {
                state: f.path("state")?,
                worker: f.take("worker").ok(),
                model: f.take("model")?,
                parts: f.take("parts").unwrap_or_else(|_| "all".into()),
                to: f.path("to")?,
                during: f.yes("during-sessions"),
                verify: f.yes("verify"),
            };
            share::fetch(fetch, stopping()).await
        }
        "layout" => {
            let mut f = Flags::parse(rest, &["dir", "files"])?;
            println!("{}", crypto::text(share_files::describe(&f.path("dir")?, &f.take("files")?)?));
            Ok(())
        }
        "report" => {
            print!("{}", report::show(&Flags::parse(rest, &["state"])?.path("state")?)?);
            Ok(())
        }
        "join" => {
            let mut f = Flags::parse(rest, &["state", "server", "pin", "name", "devices"])?;
            let devices = f.take("devices").unwrap_or_else(|_| "Vulkan0".into());
            let j = client::Join {
                state: f.path("state")?,
                server: f.address("server")?,
                pin: f.take("pin")?.to_lowercase(),
                name: f.take("name").ok(),
                devices: devices.split(',').map(String::from).collect(),
            };
            println!("{}", client::join(j).await?);
            Ok(())
        }
        "work" => {
            let names = ["state", "exe", "exe-sha256", "plan", "plan-sha256", "offer", "once", "direct", "direct-address", "direct-listen",
                "share", "share-model", "share-parts", "share-max-mbps", "share-during-sessions"];
            let mut f = Flags::parse(rest, &names)?;
            let named = f.0.contains_key("direct-address").then(|| f.address("direct-address")).transpose()?;
            let direct = peers::Options::parse(f.take("direct").ok(), named, f.take("direct-listen").ok())?;
            let sharing = f.0.keys().any(|k| k.starts_with("share"));
            let share = sharing.then(|| share::Shared::open(&f.shares("share")?)).transpose()?.map(std::sync::Arc::new);
            let w = client::Work {
                direct,
                share,
                state: f.path("state")?,
                plan: match f.path("offer") {
                    Ok(_) if f.0.keys().any(|k| !["state", "once"].contains(&k.as_str())) => return Err(USAGE.into()),
                    Ok(p) => client::Plan::Offer(Box::new(offer::Allowed::open(&p)?)),
                    Err(_) => {
                        let sha256 = f.take("plan-sha256")?;
                        crypto::digest(&sha256)?;
                        let worker = moenet_transport::Worker {
                            exe: f.path("exe")?,
                            sha256: f.take("exe-sha256")?,
                            plan: f.path("plan")?,
                        };
                        client::Plan::Fixed(worker, sha256)
                    }
                },
                once: f.yes("once"),
            };
            client::work(w, stopping()).await
        }
        "cards" => {
            let mut f = Flags::parse(rest, &["engine", "model", "write"])?;
            let to = match (f.path("model"), f.path("write")) {
                (Ok(model), Ok(to)) => Some((model, to)),
                (Err(_), Err(_)) => None,
                _ => return Err(format!("--model and --write belong together\n{USAGE}").into()),
            };
            println!("{}", inventory::run(&f.path("engine")?, to).await?);
            Ok(())
        }
        "selftest" => {
            let mut f = Flags::parse(rest, &["state", "offer"])?;
            let a = offer::Allowed::open(&f.path("offer")?)?;
            let (state, stop) = (f.path("state")?, stopping());
            if !a.verify_layers(&stop).await? {
                return Ok(());
            }
            let mut tested = selftest::all(&state, &a, stop.clone()).await?;
            if tested.is_some() && !speed::worker(&state, &a, &stop).await? {
                tested = None;
            }
            println!("{}", tested.map_or("Stopped".into(), |t| format!("{t:?}")));
            Ok(())
        }
        "session" => {
            let mut f = Flags::parse(rest, &["state", "plan"])?;
            session::run(f.path("state")?, &f.path("plan")?, stopping()).await
        }
        path if rest.is_empty() && path.ends_with(".json") => link::run(path.as_ref()).await,
        _ => Err(USAGE.into()),
    }
}

fn main() {
    let args = std::env::args().skip(1).collect();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build();
    let result = platform::no_dumps().and(rt.map_err(Error::from)).and_then(|rt| {
        let r = rt.block_on(run(args));
        // A blocked read from standard input can't be cancelled.
        rt.shutdown_background();
        r
    });
    if let Err(e) = result {
        eprintln!("moenet-net: {e}");
        std::process::exit(1);
    }
}
