//! Site-local v1 private expert interchange (e655737) and direct Flash
//! border assignment v2 (e3406d8). No network, key
//! export, automatic fallback, or outbound serialization of resolved IDs.
//! Callers authenticate the model digest, observed devices and base quotes.
use crate::{
    admission,
    binding::{Backend, Pci, Worker},
    border::{LocalAssignment, Session, Transport},
    border_bounds::adjacent,
    hierarchy::Padding,
    placement::{IPC_BYTES, MARGIN_BYTES},
    Family, Pool, Result,
};
use hmac::{Hmac, Mac};
use serde::Deserialize;
use sha2::Sha256;
use std::collections::{BTreeMap, BTreeSet};

const KIND: &str = "moenet-private-experts-v1";
fn valid(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err("invalid private expert evidence".into())
    }
}
fn hex(s: &str) -> bool {
    s.bytes()
        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
pub(crate) fn digest(s: &str) -> bool {
    s.len() == 64 && hex(s)
}
pub(crate) fn device(s: &str) -> bool {
    // The logical card suffix is a wire identifier. Only native ordinals use u16.
    s.strip_prefix("Vulkan")
        .is_some_and(|v| v.len() <= 5 && v.parse::<u32>().is_ok_and(|n| n.to_string() == v))
}
pub(crate) fn site(s: &str) -> bool {
    (1..=96).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct List {
    kind: String,
    model_sha256: String,
    key: String,
    sets: Vec<Set>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Set {
    layer: u32,
    ids: Vec<u32>,
}
// A present null does not mean an omitted field in the private route.
fn present<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Transfer {
    site: String,
    from: String,
    to: String,
    #[serde(default, deserialize_with = "present")]
    to_site: Option<String>,
    #[serde(default, deserialize_with = "present")]
    padding: Option<String>,
    layer: u32,
    experts: u32,
    set: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Wire {
    version: u8,
    model_sha256: String,
    #[serde(default)]
    inexact: bool,
    layers: Vec<(String, u32)>,
    moves: Vec<Transfer>,
}

fn parse<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|_| "malformed private expert input".into())
}
fn directed(m: &Transfer) -> (String, String) {
    (
        format!("{}/{}", m.site, m.from),
        format!("{}/{}", m.to_site.as_ref().unwrap_or(&m.site), m.to),
    )
}

/// Matching HMAC input for owner-side private pricing and list loading.
pub(crate) fn set_digest(key: &[u8; 32], model: &str, layer: u32, ids: &[u32]) -> Result<String> {
    valid(
        digest(model)
            && (1..=64).contains(&layer)
            && (1..=480).contains(&ids.len())
            && ids.iter().all(|&id| id < 512)
            && ids.windows(2).all(|v| v[0] < v[1]),
    )?;
    let mut h = Hmac::<Sha256>::new_from_slice(key).map_err(|_| "invalid private key")?;
    h.update(&serde_json::to_vec(&(KIND, model, layer, ids)).map_err(|_| "invalid private set")?);
    Ok(format!("{:x}", h.finalize().into_bytes()))
}
/// Report counts only with the additional explicit private opt-in.
pub fn share_counts(share: bool, private: bool, share_private: bool) -> bool {
    share && (!private || share_private)
}

pub struct Route {
    model: Family,
    wire: Wire,
}
pub struct Card<'a> {
    pub name: &'a str,
    pub worker: Worker<'a>,
    pub pci: Pci,
    pub ordinal: u16,
    pub admission_v2: bool,
    pub overlap: bool,
    pub expert_ipc: bool,
    /// Whole-stage quote for this exact contiguous interval, before moves.
    pub first: u32,
    pub last: u32,
    pub base: u64,
    pub capacity: u64,
}
pub struct Admitted<'a> {
    route: &'a Route,
    prefix: Option<[u8; 16]>,
    pub usage: Vec<u64>,
    pub ipc: Vec<u64>,
    pub inexact: Vec<bool>,
}

impl Route {
    /// The 40 kB transport budget is also enforced on the original input.
    pub fn parse(model: Family, expected: &str, bytes: &[u8]) -> Result<Self> {
        valid(bytes.len() <= 40000 && digest(expected))?;
        let wire: Wire = parse(bytes)?;
        valid(
            (wire.version == 1 || (wire.version == 2 && model == Family::Flash))
                && wire.model_sha256 == expected
                && (2..=72).contains(&wire.layers.len())
                && wire.moves.len() <= 256,
        )?;
        let layers = model.routed().len() as u32;
        let mut owners = BTreeMap::new();
        let mut sites = vec![];
        let mut end = 0;
        for (id, n) in &wire.layers {
            let (host, dev) = id.split_once('/').ok_or("missing private site")?;
            let next =
                admission::advance(end, *n, layers).ok_or("invalid private layer interval")?;
            valid(site(host) && device(dev) && owners.insert(id.clone(), (end, next)).is_none())?;
            if sites.last() != Some(&host) {
                valid(!sites.contains(&host))?;
                sites.push(host);
            }
            end = next;
        }
        valid(end == layers && sites.len() >= 2)?;
        if model == Family::Nano {
            // Up to eight remote sites. The caller authenticates the roster.
            valid(sites.len() <= 9 && sites[0] == "coordinator")?;
            let mut per_site = BTreeMap::new();
            for (id, _) in &wire.layers {
                let n = per_site.entry(id.split_once('/').unwrap().0).or_insert(0);
                *n += 1;
                valid(*n <= 8)?;
            }
        } else {
            valid(
                wire.layers[1]
                    .0
                    .split_once('/')
                    .is_some_and(|(h, _)| h != sites[0]),
            )?;
        }
        let mut used = BTreeSet::new();
        let mut counts = BTreeMap::new();
        let mut helpers = BTreeSet::new();
        let mut has_border = false;
        for m in &wire.moves {
            let (from, to) = directed(m);
            valid(
                site(&m.site)
                    && device(&m.from)
                    && device(&m.to)
                    && from != to
                    && owners.contains_key(&to)
                    && owners
                        .get(&from)
                        .is_some_and(|&(a, b)| a < m.layer && m.layer <= b)
                    && digest(&m.set)
                    && used.insert(&m.set)
                    && helpers.insert((m.layer, to.clone())),
            )?;
            if let Some(other) = &m.to_site {
                let (a, b) = owners[&to];
                valid(
                    wire.version == 2
                        && site(other)
                        && other != &m.site
                        && matches!(m.padding.as_deref(), None | Some("none" | "bucket16"))
                        && adjacent(a + 1, b, owners[&from].0 + 1, m.layer),
                )?;
                has_border = true;
            } else {
                valid(m.padding.is_none())?;
            }
            let n = counts.entry(m.layer).or_insert(0);
            *n = admission::moved(*n, m.experts).ok_or("invalid private bank total")?;
        }
        valid((wire.version == 2) == has_border)?;
        Ok(Self { model, wire })
    }

    /// Active cards are bound in route order. Different backends may share
    /// an ordinal, but a site cannot alias the same physical PCI address.
    pub fn admit<'a>(&'a self, cards: &[Card<'_>]) -> Result<Admitted<'a>> {
        self.admit_with_policy(cards, false)
    }

    /// Require independent local consent as well as the route flag for a
    /// backend, architecture or kernel change that could alter output bits.
    pub fn admit_with_policy<'a>(
        &'a self,
        cards: &[Card<'_>],
        allow_inexact: bool,
    ) -> Result<Admitted<'a>> {
        self.admit_checked(cards, allow_inexact, None)
    }

    /// Exact v2 admission. Supply negotiated evidence for all active links
    /// and the sender's fetch budget if it needs additional layer files.
    /// The transport fingerprint must belong to this authenticated plan.
    pub fn admit_borders<'a>(
        &'a self,
        cards: &[Card<'_>],
        transport: Transport<'_>,
    ) -> Result<Admitted<'a>> {
        self.admit_checked(cards, false, Some(transport))
    }

    fn admit_checked<'a>(
        &'a self,
        cards: &[Card<'_>],
        allow_inexact: bool,
        transport: Option<Transport<'_>>,
    ) -> Result<Admitted<'a>> {
        let w = &self.wire;
        valid(cards.len() == w.layers.len() && (w.version == 2) == transport.is_some())?;
        let mut indices = BTreeMap::new();
        let mut sites = Vec::new();
        let mut physical = BTreeSet::new();
        let mut ordinals = BTreeSet::new();
        let mut end = 0;
        for (i, (card, (id, n))) in cards.iter().zip(&w.layers).enumerate() {
            let host = id.split_once('/').ok_or("private card")?.0;
            if sites.last() != Some(&host) {
                sites.push(host);
            }
            valid(
                card.name == id
                    && card.first == end + 1
                    && card.last == end + n
                    && physical.insert((host, card.pci))
                    && card.ordinal < u16::MAX
                    && ordinals.insert((host, backend_id(card.worker.backend), card.ordinal)),
            )?;
            end += n;
            indices.insert(id.clone(), i);
        }
        if let Some(t) = &transport {
            t.check(&sites)?;
        }
        let mut pairs = BTreeSet::new();
        let mut out = vec![0; cards.len()];
        let mut incoming = out.clone();
        let mut ipc = out.clone();
        let mut inexact = vec![];
        let g = self.model.config();
        for m in &w.moves {
            let (from, to) = directed(m);
            let (a, b) = (indices[&from], indices[&to]);
            let far = m.to_site.is_some();
            if let Some(first) = &m.to_site {
                transport
                    .as_ref()
                    .ok_or("missing border transport")?
                    .confirm(first, &m.site, cards[b].first, m.layer)?;
            }
            let mixed = cards[a].worker.mixed_kernel(cards[b].worker);
            valid(!mixed || (w.inexact && allow_inexact))?;
            inexact.push(mixed);
            for &i in &[a, b] {
                let c = &cards[i];
                valid(
                    c.admission_v2
                        && c.worker.pool_worker()
                        && match self.model {
                            Family::Flash => i > 0 && (far || (c.expert_ipc && c.worker.flash_ipc)),
                            Family::Nano => c.overlap,
                        },
                )?;
            }
            let bytes = 2 * g.latent as u64 * g.expert_width as u64 * 17 / 32 * m.experts as u64;
            out[a] += bytes;
            incoming[b] += bytes;
            if pairs.insert((a, b)) {
                ipc[a] += IPC_BYTES;
                ipc[b] += IPC_BYTES;
                if far {
                    // Sender needs the router and projection for the next group
                    // and its own copy of the full sixteen-row input.
                    ipc[b] += 4
                        * (g.streams
                            + g.width
                            + g.width * g.experts
                            + g.experts
                            + g.width * g.latent
                            + g.max_rows * g.width * g.streams) as u64;
                }
            }
        }
        let usage = cards
            .iter()
            .enumerate()
            .map(|(i, c)| {
                admission::usage(
                    c.base,
                    out[i],
                    incoming[i],
                    ipc[i],
                    if ipc[i] == 0 { 0 } else { MARGIN_BYTES },
                    c.capacity,
                )
                .ok_or("private expert budget exceeded".into())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Admitted {
            route: self,
            prefix: transport.map(|t| t.fingerprint[..16].try_into().unwrap()),
            usage,
            ipc,
            inexact,
        })
    }
}

fn backend_id(b: Backend) -> u8 {
    b as u8
}

impl Admitted<'_> {
    pub fn requires_local_list(&self, host: &str) -> bool {
        self.route
            .wire
            .moves
            .iter()
            .any(|m| m.site == host || m.to_site.as_deref() == Some(host))
    }
    /// Return only this site's CPU pools by native block. The local JSON
    /// stays private. The caller must protect any returned Pool handles.
    pub fn local_pools(&self, host: &str, bytes: &[u8]) -> Result<BTreeMap<usize, Pool>> {
        valid(self.prefix.is_none())?;
        let mut sets = self.local_sets(host, bytes)?;
        self.resolve(host, |m| {
            let s = sets.remove(&m.set).ok_or("missing private set")?;
            valid(s.layer == m.layer)?;
            Ok(s.ids)
        })
    }

    fn local_sets(&self, host: &str, bytes: &[u8]) -> Result<BTreeMap<String, Set>> {
        valid(bytes.len() <= 1 << 24 && site(host))?;
        let list: List = parse(bytes)?;
        valid(
            list.kind == KIND
                && list.model_sha256 == self.route.wire.model_sha256
                && digest(&list.key)
                && (1..=4096).contains(&list.sets.len()),
        )?;
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = u8::from_str_radix(&list.key[2 * i..2 * i + 2], 16)
                .map_err(|_| "invalid private key")?;
        }
        let mut sets = BTreeMap::new();
        let routed = self.route.model.routed();
        for item in list.sets {
            valid(
                (1..=routed.len() as u32).contains(&item.layer)
                    && (1..=480).contains(&item.ids.len())
                    && item.ids.iter().all(|&id| id < 512)
                    && item.ids.windows(2).all(|v| v[0] < v[1]),
            )?;
            let name = set_digest(&key, &list.model_sha256, item.layer, &item.ids)?;
            sets.insert(name, item);
        }
        Ok(sets)
    }

    /// Resolve both sides on a middle worker from the same local private
    /// list. Reject overlap between same-site and cross-site helpers. Use
    /// this method for a combined launch with ordinary local expert pools.
    pub fn local_assignment(&self, host: &str, bytes: &[u8]) -> Result<LocalAssignment> {
        let prefix = self.prefix.ok_or("missing border transport")?;
        valid(self.requires_local_list(host))?;
        let mut sets = self.local_sets(host, bytes)?;
        let mut pools = BTreeMap::<usize, Vec<Vec<u32>>>::new();
        let mut borders = BTreeMap::new();
        let mut used = BTreeSet::new();
        for m in &self.route.wire.moves {
            if m.site != host && m.to_site.as_deref() != Some(host) {
                continue;
            }
            let s = sets.remove(&m.set).ok_or("missing private set")?;
            valid(
                s.layer == m.layer
                    && s.ids.len() == m.experts as usize
                    && s.ids.iter().all(|&id| used.insert((m.layer, id))),
            )?;
            let layer = m.layer as usize;
            let block = Family::Flash.routed()[layer - 1];
            if m.to_site.is_some() {
                let padding = if m.padding.as_deref() == Some("none") {
                    Padding::None
                } else {
                    Padding::Bucket16
                };
                let session = Session::new(layer, prefix, padding, &s.ids)?;
                valid(borders.insert(block, session).is_none())?;
            } else {
                pools.entry(block).or_default().push(s.ids);
            }
        }
        let pools = pools
            .into_iter()
            .map(|(block, ids)| Ok((block, Pool::explicit(512, &ids)?)))
            .collect::<Result<_>>()?;
        Ok(LocalAssignment { pools, borders })
    }

    /// For a border-only worker. Same-site helpers require the full
    /// assignment so their reservations cannot be silently dropped.
    pub fn local_borders(&self, host: &str, bytes: &[u8]) -> Result<BTreeMap<usize, Session>> {
        let assignment = self.local_assignment(host, bytes)?;
        valid(assignment.pools.is_empty())?;
        Ok(assignment.borders)
    }

    /// Read the v2 list under the same owner-only checks as [Self::local_file].
    pub fn local_assignment_file(
        &self,
        host: &str,
        path: &std::path::Path,
    ) -> Result<LocalAssignment> {
        self.local_assignment(host, &moenet_private_file::read(path)?)
    }

    /// In-process equivalent of local_pools for the owner that issued the
    /// approved quotes. No key or plaintext list is sent to the planner.
    pub fn offered_pools(
        &self,
        host: &str,
        prices: &crate::owner_prices::OwnerPrices,
    ) -> Result<BTreeMap<usize, Pool>> {
        valid(self.prefix.is_none())?;
        valid(prices.matches_model(self.route.model, &self.route.wire.model_sha256))?;
        prices.check_quoted(
            self.route
                .wire
                .moves
                .iter()
                .filter(|m| m.site == host)
                .map(|m| {
                    (
                        m.layer,
                        m.from.as_str(),
                        m.to.as_str(),
                        m.experts,
                        m.set.as_str(),
                    )
                }),
        )?;
        self.resolve(host, |m| {
            Ok(prices
                .offered_set(&m.set, m.layer as usize, m.experts as usize)?
                .to_vec())
        })
    }

    fn resolve(
        &self,
        host: &str,
        mut get: impl FnMut(&Transfer) -> Result<Vec<u32>>,
    ) -> Result<BTreeMap<usize, Pool>> {
        let mut groups = BTreeMap::new();
        let routed = self.route.model.routed();
        for m in self.route.wire.moves.iter().filter(|m| m.site == host) {
            let ids = get(m)?;
            valid(ids.len() == m.experts as usize)?;
            groups
                .entry(routed[m.layer as usize - 1])
                .or_insert_with(Vec::new)
                .push(ids);
        }
        valid(!groups.is_empty())?;
        groups
            .into_iter()
            .map(|(block, ids)| Ok((block, Pool::explicit(512, &ids)?)))
            .collect()
    }

    pub fn local_file(&self, host: &str, path: &std::path::Path) -> Result<BTreeMap<usize, Pool>> {
        self.local_pools(host, &moenet_private_file::read(path)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    // Synthetic vectors from the Node v1 createHmac/JSON.stringify routine.
    const SET: &str = "579491d8d68747d2dae7886b1a05a37eb1338024254e66d75b02afe52ad99264";
    const OVERLAP: &str = "0c18c53c01e77fb100dad9fa984dc7e84cfcdc8178304387b80d71bf29c6a6f3";
    const HOST: &str = "0123456789abcdef";

    fn spec(model: Family) -> Value {
        json!({"version":1,"modelSha256":"ab".repeat(32),
            "layers":[["coordinator/Vulkan0",1],["0123456789abcdef/Vulkan0",1],
                ["0123456789abcdef/Vulkan1",1],["0123456789abcdef/Vulkan2",model.routed().len()-3]],
            "moves":[{"site":HOST,"from":"Vulkan0","to":"Vulkan1","layer":2,"experts":2,"set":SET}]})
    }
    fn parse_route(model: Family, v: &Value) -> Result<Route> {
        Route::parse(model, &"ab".repeat(32), &serde_json::to_vec(v).unwrap())
    }
    fn cards(r: &Route) -> Vec<Card<'_>> {
        let mut end = 0;
        r.wire
            .layers
            .iter()
            .enumerate()
            .map(|(i, (name, n))| {
                let first = end + 1;
                end += n;
                Card {
                    name,
                    worker: Worker {
                        backend: Backend::Hip,
                        arch: "gfx",
                        path: crate::placement::Kernel::DotWave,
                        int8: true,
                        expert_pool_v1: true,
                        nano_split_v1: true,
                        flash_ipc: true,
                    },
                    pci: Pci::parse(&format!("0000:00:{i:02x}.0")).unwrap(),
                    ordinal: i as u16,
                    admission_v2: true,
                    overlap: true,
                    expert_ipc: true,
                    first,
                    last: end,
                    base: 2 << 30,
                    capacity: 3 << 30,
                }
            })
            .collect()
    }
    fn list() -> Value {
        json!({"kind":KIND,"modelSha256":"ab".repeat(32),"key":"01".repeat(32),
            "sets":[{"layer":2,"ids":[1,3]}]})
    }

    fn border_spec() -> Value {
        let model = "ab".repeat(32);
        let name = set_digest(&[1; 32], &model, 3, &[1, 3]).unwrap();
        json!({"version":2,"modelSha256":model,
            "layers":[["home/Vulkan0",1],["a/Vulkan0",1],["b/Vulkan0",12],["b/Vulkan1",22]],
            "moves":[{"site":"b","from":"Vulkan0","to":"Vulkan0","toSite":"a","layer":3,"experts":2,"set":name}]})
    }
    fn hops() -> [crate::border::Hop<'static>; 3] {
        use crate::hierarchy::{Format, Formats};
        [("home", "a"), ("a", "b"), ("b", "home")].map(|(from, to)| crate::border::Hop {
            from,
            to,
            formats: Formats {
                prefill: Format::Float32,
                decode: Format::Float32,
            },
            direct: from == "a",
            sends_border: from == "a",
            accepts_border: to == "b",
            sender_fetch: None,
        })
    }

    #[test]
    fn border_admission_prices_an_extra_group_and_requires_the_direct_peer() {
        let r = parse_route(Family::Flash, &border_spec()).unwrap();
        let mut c = cards(&r);
        for card in &mut c {
            card.expert_ipc = false;
        }
        assert!(r.admit(&c).is_err());
        let admit = |cards: &[Card<'_>], h: &[crate::border::Hop<'_>], joined| {
            r.admit_borders(
                cards,
                Transport {
                    fingerprint: [7; 32],
                    hops: h,
                    joined,
                },
            )
        };
        let a = admit(&c, &hops(), false).unwrap();
        let extra = 4 * (3 + 5632 + 5632 * 512 + 512 + 5632 * 1536 + 16 * 5632 * 3);
        assert_eq!(a.ipc, [0, IPC_BYTES + extra, IPC_BYTES, 0]);
        assert_eq!(a.usage[1], c[1].base + 2 * 11_698_176 + a.ipc[1]);
        assert_eq!(a.usage[2], c[2].base - 2 * 11_698_176 + a.ipc[2]);
        let mut l = list();
        l["sets"][0]["layer"] = json!(3);
        for host in ["a", "b"] {
            let local = a
                .local_borders(host, &serde_json::to_vec(&l).unwrap())
                .unwrap();
            let s = &local[&5];
            assert_eq!(s.held(), [1, 3]);
            assert_eq!(s.padding(), Padding::Bucket16);
            assert!(a
                .local_borders(host, &serde_json::to_vec(&list()).unwrap())
                .is_err());
        }
        assert!(admit(&c, &hops(), true).is_err());
        let mut h = hops();
        h[1].direct = false;
        assert!(admit(&c, &h, false).is_err());
        h[1].direct = true;
        h[1].sender_fetch = Some((&[2], 0));
        assert!(admit(&c, &h, false).is_err());
        h[1].sender_fetch = Some((&[2], 1));
        assert!(admit(&c, &h, false).is_ok());
        h[0].formats.decode = crate::hierarchy::Format::Bf16;
        assert!(admit(&c, &h, false).is_err());
        c[1].capacity = a.usage[1] + MARGIN_BYTES;
        assert!(admit(&c, &hops(), false).is_ok());
        c[1].capacity -= 1;
        assert!(admit(&c, &hops(), false).is_err());
    }

    #[test]
    fn border_route_disallows_unapproved_or_overlapping_sets() {
        for (key, value) in [
            ("toSite", json!("home")),
            ("layer", json!(4)),
            ("padding", json!("full")),
            ("padding", Value::Null),
            ("ids", json!([1, 3])),
        ] {
            let mut v = border_spec();
            v["moves"][0][key] = value;
            assert!(parse_route(Family::Flash, &v).is_err());
        }
        let mut v = border_spec();
        let name = set_digest(&[1; 32], &"ab".repeat(32), 3, &[3, 4]).unwrap();
        v["moves"]
            .as_array_mut()
            .unwrap()
            .push(json!({"site":"b","from":"Vulkan0","to":"Vulkan1",
            "layer":3,"experts":2,"set":name}));
        let r = parse_route(Family::Flash, &v).unwrap();
        let a = r
            .admit_borders(
                &cards(&r),
                Transport {
                    fingerprint: [7; 32],
                    hops: &hops(),
                    joined: false,
                },
            )
            .unwrap();
        let mut l = list();
        l["sets"] = json!([{"layer":3,"ids":[1,3]},{"layer":3,"ids":[3,4]}]);
        assert!(a
            .local_assignment("b", &serde_json::to_vec(&l).unwrap())
            .is_err());
    }
    #[test]
    fn approved_quotes_resolve_locally_for_both_families() {
        for model in [Family::Flash, Family::Nano] {
            let mut owner = crate::owner_prices::tests::example(model, true);
            let sha = "a".repeat(64);
            let q = json!({"version":1,"modelSha256":sha,"cards":["Vulkan0"],
               "splits":[{"layer":2,"from":"Vulkan0","helpers":[["Vulkan1",64],["Vulkan2",128]]}]});
            let a = owner.answer(&q).unwrap();
            let mut plan = spec(model);
            plan["modelSha256"] = json!(sha);
            plan["moves"] = json!([
                {"site":HOST,"from":"Vulkan0","to":"Vulkan1","layer":2,"experts":64,"set":a["splits"][0]["sets"][0]},
                {"site":HOST,"from":"Vulkan0","to":"Vulkan2","layer":2,"experts":128,"set":a["splits"][0]["sets"][1]}
            ]);
            let route = Route::parse(model, &sha, &serde_json::to_vec(&plan).unwrap()).unwrap();
            let mut c = cards(&route);
            for card in &mut c {
                card.base = 8 << 30;
                card.capacity = 16 << 30;
            }
            let admitted = route.admit(&c).unwrap();
            let pools = admitted.offered_pools(HOST, &owner).unwrap();
            let lanes = pools[&model.routed()[1]].lanes();
            assert_eq!(lanes[1], (8..72).collect::<Vec<_>>());
            assert_eq!(lanes[2], (72..200).collect::<Vec<_>>());
            assert!(admitted
                .offered_pools(HOST, &crate::owner_prices::tests::example(model, true))
                .is_err());
        }
    }
    #[test]
    fn node_digest_binds_private_ids_to_site_layer_count_and_model() {
        for model in [Family::Nano, Family::Flash] {
            let r = parse_route(model, &spec(model)).unwrap();
            let mut c = cards(&r);
            let a = r.admit(&c).unwrap();
            assert_eq!(a.ipc, [0, IPC_BYTES, IPC_BYTES, 0]);
            assert_eq!(a.usage[1] + a.usage[2], (4 << 30) + 2 * IPC_BYTES);
            let pools = a
                .local_pools(HOST, &serde_json::to_vec(&list()).unwrap())
                .unwrap();
            assert_eq!(pools[&model.routed()[1]].lanes()[1], [1, 3]);
            assert!(a
                .local_pools("other", &serde_json::to_vec(&list()).unwrap())
                .is_err());
            let mut wrong = list();
            wrong["key"] = json!("02".repeat(32));
            assert!(a
                .local_pools(HOST, &serde_json::to_vec(&wrong).unwrap())
                .is_err());
            c[2].capacity = a.usage[2] + MARGIN_BYTES;
            assert!(r.admit(&c).is_ok());
            c[2].capacity -= 1;
            assert!(r.admit(&c).is_err());
            c[2].capacity += 1;
            c[2].worker.arch = "other";
            assert!(r.admit(&c).is_err());
            assert!(r.admit_with_policy(&c, true).is_err());
            let mut mixed = spec(model);
            mixed["inexact"] = json!(true);
            let request = parse_route(model, &mixed).unwrap();
            assert!(request.admit(&c).is_err());
            assert_eq!(request.admit_with_policy(&c, true).unwrap().inexact, [true]);
            c[2].worker.arch = "gfx";
            c[2].admission_v2 = false;
            assert!(r.admit(&c).is_err());
        }
        assert!(!share_counts(true, true, false));
        assert!(share_counts(true, true, true));
        assert!(!share_counts(false, true, true));
    }
    #[test]
    fn whole_layer_private_layout_needs_no_list() {
        let mut v = spec(Family::Flash);
        v["moves"] = json!([]);
        let r = parse_route(Family::Flash, &v).unwrap();
        let a = r.admit(&cards(&r)).unwrap();
        assert!(!a.requires_local_list(HOST));
        assert_eq!(a.usage, [2 << 30; 4]);
    }
    #[test]
    fn ids_on_wire_overlap_and_stale_counts_are_rejected() {
        let mut v = spec(Family::Flash);
        v["moves"][0]["ids"] = json!([1, 3]);
        assert!(parse_route(Family::Flash, &v).is_err());
        let mut v = spec(Family::Flash);
        v["moves"][0]["experts"] = json!(481);
        assert!(parse_route(Family::Flash, &v).is_err());
        v["moves"][0]["experts"] = json!(1);
        let r = parse_route(Family::Flash, &v).unwrap();
        assert!(r
            .admit(&cards(&r))
            .unwrap()
            .local_pools(HOST, &serde_json::to_vec(&list()).unwrap())
            .is_err());
        let mut v = spec(Family::Flash);
        let mut m = v["moves"][0].clone();
        m["to"] = json!("Vulkan2");
        m["set"] = json!(OVERLAP);
        v["moves"].as_array_mut().unwrap().push(m);
        let r = parse_route(Family::Flash, &v).unwrap();
        let mut l = list();
        l["sets"]
            .as_array_mut()
            .unwrap()
            .push(json!({"layer":2,"ids":[1,8]}));
        assert!(r
            .admit(&cards(&r))
            .unwrap()
            .local_pools(HOST, &serde_json::to_vec(&l).unwrap())
            .is_err());
    }
}
