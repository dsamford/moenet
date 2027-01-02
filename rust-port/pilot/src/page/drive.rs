//! Carry out the steps, first with the mouse at 1440 pixels, then once more
//! with the keyboard alone at 320 pixels.
use super::{
    browser::{Browser, ADDRESS},
    valid, R, SHOTS, TOOL,
};
use base64ct::{Base64, Encoding};
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

const PROBE: &str = include_str!("probe.js");
const LOST: &str = "<!doctype html><html lang=\"en\"><title>No picture</title><p>The page stopped answering before this state.</p></html>";
const SETTLE: Duration = Duration::from_millis(80);
/// How long an expectation may take to come true.
const PATIENCE: Duration = Duration::from_secs(2);
const TABS: usize = 250;
const TALLEST: u64 = 6000;

/// Name, key code and modifiers of a key such as `Enter` or `Shift+Tab`.
pub fn key(name: &str) -> R<(String, u32, u32)> {
    let (mut bits, mut rest) = (0, name);
    while let Some((m, r)) = rest.split_once('+') {
        bits |= match m {
            "Alt" => 1,
            "Control" => 2,
            "Shift" => 8,
            _ => return Err(format!("unknown key {name}")),
        };
        rest = r;
    }
    let code = match rest {
        "Tab" => 9,
        "Enter" => 13,
        "Escape" => 27,
        "Space" => 32,
        "End" => 35,
        "Home" => 36,
        "ArrowLeft" => 37,
        "ArrowUp" => 38,
        "ArrowRight" => 39,
        "ArrowDown" => 40,
        "Backspace" => 8,
        "Delete" => 46,
        r if r.len() == 1 && r.as_bytes()[0].is_ascii_alphanumeric() => {
            r.as_bytes()[0].to_ascii_uppercase() as u32
        }
        _ => return Err(format!("unknown key {name}")),
    };
    Ok((rest.to_owned(), code, bits))
}

struct Driver<'a> {
    b: Browser,
    world: Value,
    keyboard: bool,
    size: (u32, u32),
    out: &'a Path,
    problems: Vec<String>,
    shots: Vec<String>,
    fails: usize,
    /// Parts that ran to their end, as run and part.
    done: Vec<Value>,
}
impl Driver<'_> {
    fn new_world(&mut self) -> R<()> {
        let tree = self.b.call("Page.getFrameTree", json!({}))?;
        let frame = &tree["frameTree"]["frame"]["id"];
        let w = self.b.call(
            "Page.createIsolatedWorld",
            json!({"frameId":frame,"worldName":"check"}),
        )?;
        let run = json!({"expression":format!("globalThis.probe = {PROBE}; 1"),"contextId":w["executionContextId"]});
        self.b.call("Runtime.evaluate", run)?;
        self.world = w["executionContextId"].clone();
        Ok(())
    }
    /// Evaluate in our own world. A page that loaded itself again gets a new one.
    fn eval(&mut self, code: &str, by_value: bool) -> R<Value> {
        for again in [true, false] {
            let args = json!({"expression":code,"contextId":self.world,"returnByValue":by_value,"awaitPromise":true});
            match self.b.call("Runtime.evaluate", args) {
                Ok(v) if v["exceptionDetails"].is_null() => return Ok(v["result"].clone()),
                Ok(v) => {
                    let d = v["exceptionDetails"]["exception"]["description"].as_str();
                    let d = d.unwrap_or("error").lines().next().unwrap_or("").to_owned();
                    if !again || !d.contains("probe is not defined") {
                        return Err(d);
                    }
                    self.new_world()?;
                }
                Err(e) if again && e.contains("context") => self.new_world()?,
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }
    fn probe(&mut self, code: &str) -> R<Value> {
        Ok(self.eval(&format!("probe.{code}"), true)?["value"].clone())
    }
    fn on(&mut self, e: &str, code: &str) -> R<Value> {
        let args = json!({"objectId":e,"functionDeclaration":format!("function(){{return probe.{code}(this)}}"),"returnByValue":true});
        let v = self.b.call("Runtime.callFunctionOn", args)?;
        if !v["exceptionDetails"].is_null() {
            return Err(format!("{code} failed on the element"));
        }
        Ok(v["result"]["value"].clone())
    }
    fn settle(&mut self) -> R<()> {
        self.b.rest(SETTLE)
    }
    fn resize(&mut self, (w, h): (u32, u32)) -> R<()> {
        self.size = (w, h);
        let args = json!({"width":w,"height":h,"deviceScaleFactor":1,"mobile":false});
        self.b.call("Emulation.setDeviceMetricsOverride", args)?;
        self.settle()
    }
    fn load(&mut self) -> R<()> {
        // A dialog on leaving must not keep the old page.
        self.b.accept = true;
        let v = self.b.call("Page.navigate", json!({"url":ADDRESS}))?;
        if let Some(e) = v["errorText"].as_str() {
            return Err(format!("the page did not load: {e}"));
        }
        let end = Instant::now() + Duration::from_secs(10);
        loop {
            self.new_world()?;
            if self.eval("document.readyState", true)?["value"] == "complete" {
                return self.settle();
            }
            if Instant::now() > end {
                return Err("the page does not finish loading".into());
            }
            self.b.rest(SETTLE)?;
        }
    }

    /// Every element that a target names, usable ones only.
    fn all(&mut self, t: &Value) -> R<Vec<String>> {
        let mut out = vec![];
        if let Some(css) = t["css"].as_str() {
            let list = self.eval(&format!("probe.all({})", json!(css)), false)?;
            let args = json!({"objectId":list["objectId"],"ownProperties":true});
            let all = self.b.call("Runtime.getProperties", args)?;
            for p in all["result"].as_array().into_iter().flatten() {
                if p["name"].as_str().is_some_and(|n| n.parse::<u32>().is_ok()) {
                    out.extend(p["value"]["objectId"].as_str().map(str::to_owned));
                }
            }
            return Ok(out);
        }
        let root = self.eval("document", false)?;
        let args = json!({"objectId":root["objectId"],"role":t["role"],"accessibleName":t["name"]});
        let found = self.b.call("Accessibility.queryAXTree", args)?;
        for n in found["nodes"].as_array().into_iter().flatten() {
            let (id, world) = (&n["backendDOMNodeId"], &self.world);
            if n["ignored"] == true || id.is_null() {
                continue;
            }
            let args = json!({"backendNodeId":id,"executionContextId":world});
            let e = self.b.call("DOM.resolveNode", args)?;
            if let Some(e) = e["object"]["objectId"].as_str() {
                if self.on(e, "usable")? == true {
                    out.push(e.to_owned());
                }
            }
        }
        Ok(out)
    }
    fn find(&mut self, t: &Value) -> R<String> {
        let mut all = self.all(t)?;
        match t["nth"].as_u64() {
            Some(n) if n as usize <= all.len() => Ok(all.swap_remove(n as usize - 1)),
            None if all.len() == 1 => Ok(all.remove(0)),
            _ => Err(format!("{} usable elements match {t}", all.len())),
        }
    }
    fn wait_for(&mut self, t: &Value) -> R<String> {
        let end = Instant::now() + PATIENCE;
        loop {
            match self.find(t) {
                Err(_) if Instant::now() < end => self.b.rest(SETTLE)?,
                other => return other,
            }
        }
    }

    fn press(&mut self, name: &str) -> R<()> {
        let (k, code, bits) = key(name)?;
        let (key, text) = match k.as_str() {
            "Space" => (" ", " "),
            "Enter" => ("Enter", "\r"),
            k if k.len() == 1 && bits & 3 == 0 => (k, k),
            k => (k, ""),
        };
        let name = match k.as_str() {
            k if k.len() == 1 && k.as_bytes()[0].is_ascii_digit() => format!("Digit{k}"),
            k if k.len() == 1 => format!("Key{}", k.to_uppercase()),
            k => k.to_owned(),
        };
        let mut v = json!({"type":if text.is_empty(){"rawKeyDown"}else{"keyDown"},"key":key,"code":name,
            "windowsVirtualKeyCode":code,"modifiers":bits});
        if !text.is_empty() {
            v["text"] = json!(text);
        }
        if bits == 2 && k.eq_ignore_ascii_case("a") {
            v["commands"] = json!(["selectAll"]);
        }
        self.b.call("Input.dispatchKeyEvent", v.clone())?;
        v["type"] = json!("keyUp");
        v["text"].take();
        let v: serde_json::Map<_, _> = v
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| !["text", "commands"].contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        self.b.call("Input.dispatchKeyEvent", v.into())?;
        Ok(())
    }
    fn mouse(&mut self, e: &str) -> R<()> {
        // The page may still be scrolling smoothly.
        let mut p = self.on(e, "point")?;
        for _ in 0..40 {
            self.b.rest(Duration::from_millis(50))?;
            let now = self.on(e, "point")?;
            if now == p {
                break;
            }
            p = now;
        }
        if p["at"].is_null() {
            return Err("the element is covered or outside the page".into());
        }
        for (kind, buttons) in [("mouseMoved", 0), ("mousePressed", 1), ("mouseReleased", 0)] {
            let button = if kind == "mouseMoved" { "none" } else { "left" };
            self.b.call("Input.dispatchMouseEvent",
                json!({"type":kind,"x":p["at"][0],"y":p["at"][1],"button":button,"buttons":buttons,"clickCount":1}))?;
        }
        Ok(())
    }
    fn problem(&mut self, text: String) {
        if !self.problems.contains(&text) && self.problems.len() < 50 {
            self.problems.push(text);
        }
    }
    /// Move the focus to an element as a keyboard user does, and look at it.
    fn reach(&mut self, e: &str) -> R<()> {
        let about = self.on(e, "about")?;
        let already = self.on(e, "focused")? == true;
        let before = self.on(e, "look")?;
        let radio = about["type"] == "radio";
        let mut path = vec![];
        for n in 0..=TABS {
            if self.on(e, "focused")? == true {
                break;
            }
            if n == TABS {
                return Err("the keyboard does not reach the element".into());
            }
            self.press("Tab")?;
            let at = self.probe("where()")?;
            path.push(at);
            if radio && self.same_group(e)? {
                for _ in 0..50 {
                    if self.on(e, "focused")? == true {
                        break;
                    }
                    self.press("ArrowDown")?;
                }
                break;
            }
            // Once around the page is enough.
            if path.len() > 3 && path[path.len() - 1] == path[0] && path[path.len() - 2] == "page" {
                return Err("the keyboard does not reach the element".into());
            }
        }
        if self.on(e, "focused")? != true {
            return Err("the keyboard does not reach the element".into());
        }
        let name = self.probe("where()")?;
        let name = name.as_str().unwrap_or_default();
        let mut same = !already && self.on(e, "look")? == before;
        if same {
            // It may fade in.
            self.b.rest(Duration::from_millis(400))?;
            same = self.on(e, "look")? == before;
        }
        if same {
            self.problem(format!("the focus on \"{name}\" cannot be seen"));
        }
        let p = self.on(e, "point")?;
        if p["at"].is_null() {
            self.problem(format!(
                "\"{name}\" is covered or outside the page at 320 pixels"
            ));
        } else if p["clipped"] == true {
            self.problem(format!("\"{name}\" is cut off at 320 pixels"));
        }
        Ok(())
    }
    fn same_group(&mut self, e: &str) -> R<bool> {
        let code = "function(){const a=document.activeElement;return a?.type==='radio'&&a.name===this.name&&a.form===this.form}";
        let args = json!({"objectId":e,"functionDeclaration":code,"returnByValue":true});
        let v = self.b.call("Runtime.callFunctionOn", args)?;
        Ok(v["result"]["value"] == true)
    }
    fn click(&mut self, t: &Value) -> R<()> {
        let e = self.wait_for(t)?;
        let about = self.on(&e, "about")?;
        if about["disabled"] == true {
            return Err("the element is disabled".into());
        }
        if !self.keyboard {
            return self.mouse(&e);
        }
        self.reach(&e)?;
        let toggles = ["checkbox", "radio", "switch", "option"];
        let toggles = [&about["type"], &about["role"]]
            .iter()
            .any(|k| k.as_str().is_some_and(|k| toggles.contains(&k)));
        if about["type"] == "radio" {
            // The arrow keys may have chosen it already.
            if self.on(&e, "about")?["checked"] != true {
                self.press("Space")?;
            }
            return Ok(());
        }
        self.press(if toggles || about["tag"] == "summary" {
            "Space"
        } else {
            "Enter"
        })
    }
    /// The focus for typing, and what the element is.
    fn enter(&mut self, t: &Value) -> R<(String, Value)> {
        let e = self.wait_for(t)?;
        let about = self.on(&e, "about")?;
        if about["disabled"] == true {
            return Err("the element is disabled".into());
        }
        if self.keyboard {
            self.reach(&e)?;
        } else if about["tag"] == "select" {
            // A list would cover the page, so the mouse only sets the focus.
            self.b.call("DOM.focus", json!({"objectId":e}))?;
        } else {
            self.mouse(&e)?;
        }
        Ok((e, about))
    }
    fn fill(&mut self, t: &Value, text: &str) -> R<()> {
        let (e, about) = self.enter(t)?;
        if about["type"] == "range" {
            self.press("Home")?;
            for _ in 0..1000 {
                if self.on(&e, "about")?["value"] == text {
                    return Ok(());
                }
                self.press("ArrowRight")?;
            }
            return Err(format!("the slider does not reach {text}"));
        }
        self.press("Control+a")?;
        self.press("Backspace")?;
        if text.len() > 60 || text.contains('\n') {
            self.b.call("Input.insertText", json!({"text":text}))?;
            return Ok(());
        }
        for c in text.chars() {
            let c = c.to_string();
            let v = json!({"type":"keyDown","key":c,"text":c});
            self.b.call("Input.dispatchKeyEvent", v)?;
            self.b
                .call("Input.dispatchKeyEvent", json!({"type":"keyUp","key":c}))?;
        }
        Ok(())
    }
    fn select(&mut self, t: &Value, option: &str) -> R<()> {
        let (mut e, about) = self.enter(t)?;
        let options = about["options"]
            .as_array()
            .ok_or("the element is no select")?;
        let fits = |o: &&Value| {
            o[0].as_str()
                .is_some_and(|l| l.eq_ignore_ascii_case(option))
        };
        if options.iter().filter(fits).count() != 1 {
            return Err(format!("{option} is not one option"));
        }
        let goal = options.iter().position(|o| fits(&o)).unwrap() as i64;
        for _ in 0..=options.len() {
            let now = self.on(&e, "about")?["index"].as_i64().unwrap_or(-1);
            if now == goal {
                return Ok(());
            }
            self.press(if now < goal { "ArrowDown" } else { "ArrowUp" })?;
            if self.on(&e, "about")?["index"].as_i64() == Some(goal) {
                return Ok(());
            }
            // Some pages draw the list anew after every change.
            let new = self.wait_for(t)?;
            if self.on(&new, "focused")? != true {
                self.enter(t)?;
            }
            e = new;
        }
        Err(format!("{option} cannot be chosen"))
    }

    fn holds(&mut self, v: &Value) -> R<Result<(), String>> {
        if let Some(any) = v["any"].as_array() {
            let mut why = vec![];
            for e in any {
                match self.holds(e)? {
                    Ok(()) => return Ok(Ok(())),
                    Err(e) => why.push(e),
                }
            }
            return Ok(Err(why.join("; ")));
        }
        if let Some(n) = v["count"].as_u64() {
            let code = format!("all({}).length", v["css"]);
            let got = self.probe(&code)?;
            return Ok((got == n)
                .then_some(())
                .ok_or(format!("{got} elements, not {n}")));
        }
        if !v["of"].is_null() {
            let all = self.all(&v["of"])?;
            let state = v["state"].as_str().unwrap_or_default();
            if state == "absent" {
                let n = all.len();
                return Ok((n == 0)
                    .then_some(())
                    .ok_or(format!("{n} elements are there")));
            }
            let e = match self.find(&v["of"]) {
                Ok(e) => e,
                Err(e) => return Ok(Err(e)),
            };
            let a = self.on(&e, "about")?;
            if let Some(want) = v["value"].as_str() {
                let ok = a["value"] == want;
                return Ok(ok
                    .then_some(())
                    .ok_or(format!("the value is {}", a["value"])));
            }
            if let Some(want) = v["has"].as_str() {
                // Spaces say nothing about exported data.
                let plain = |s: &str| s.split_whitespace().collect::<String>();
                let ok = plain(a["value"].as_str().unwrap_or_default()).contains(&plain(want));
                return Ok(ok.then_some(()).ok_or(format!("the value has no {want}")));
            }
            let ok = match state {
                "enabled" => a["disabled"] == false,
                "disabled" => a["disabled"] == true,
                "checked" => a["checked"] == true,
                "unchecked" => a["checked"] == false,
                "invalid" => a["invalid"] == true,
                "focused" => a["focused"] == true,
                _ => true,
            };
            return Ok(ok
                .then_some(())
                .ok_or(format!("the element is not {state}")));
        }
        let code = match v["in"].as_str() {
            Some(css) => format!("text({})", json!(css)),
            None => "text()".into(),
        };
        let seen = self.probe(&code)?.as_str().unwrap_or_default().to_owned();
        let plain = |s: &str| {
            let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
            if v["case"] == true {
                s
            } else {
                s.to_lowercase()
            }
        };
        let text = plain(&seen);
        if let Some(want) = v["see"].as_str() {
            let ok = text.contains(&plain(want));
            return Ok(ok.then_some(()).ok_or(format!("\"{want}\" is not there")));
        }
        if let Some(bad) = v["not"].as_str() {
            let ok = !text.contains(&plain(bad));
            return Ok(ok.then_some(()).ok_or(format!("\"{bad}\" is there")));
        }
        let mut rest = text.as_str();
        for want in v["order"].as_array().into_iter().flatten() {
            let want = plain(want.as_str().unwrap_or_default());
            match rest.find(&want) {
                Some(at) => rest = &rest[at + want.len()..],
                None => return Ok(Err(format!("\"{want}\" does not follow in this order"))),
            }
        }
        Ok(Ok(()))
    }
    fn expect(&mut self, v: &Value) -> R<()> {
        let end = Instant::now() + PATIENCE;
        loop {
            match self.holds(v)? {
                Ok(()) => return Ok(()),
                Err(why) if Instant::now() >= end => return Err(why),
                Err(_) => self.b.rest(SETTLE)?,
            }
        }
    }

    fn shot(&mut self, name: &str) -> R<()> {
        let back = self.size;
        let size = match name {
            _ if self.keyboard => back,
            "mobile" => (390, 844),
            _ => (1440, 900),
        };
        if size != back {
            self.resize(size)?;
        }
        let tall = self.probe("height()")?.as_u64().unwrap_or(900);
        let clip = json!({"x":0,"y":0,"width":size.0,"height":tall.clamp(1, TALLEST),"scale":1});
        let args = json!({"format":"png","captureBeyondViewport":true,"clip":clip});
        let v = self.b.call("Page.captureScreenshot", args)?;
        let data = Base64::decode_vec(v["data"].as_str().unwrap_or_default())
            .map_err(|_| "broken picture")?;
        fs::write(self.out.join(format!("{name}.png")), data).map_err(|e| e.to_string())?;
        self.shots.push(name.to_owned());
        if size != back {
            self.resize(back)?;
        }
        Ok(())
    }
    fn audit(&mut self) -> R<()> {
        let l = self.probe("layout()")?;
        if l["content"].as_u64() > l["width"].as_u64() {
            let text = format!("the page is {} pixels wide at {}", l["content"], l["width"]);
            self.problem(text);
        }
        let tree = self.b.call("Accessibility.getFullAXTree", json!({}))?;
        let roles = [
            "button",
            "checkbox",
            "combobox",
            "link",
            "listbox",
            "radio",
            "searchbox",
            "slider",
            "spinbutton",
            "switch",
            "textbox",
        ];
        for n in tree["nodes"].as_array().into_iter().flatten() {
            let role = n["role"]["value"].as_str().unwrap_or_default();
            let name = n["name"]["value"].as_str().unwrap_or_default();
            if n["ignored"] != true && roles.contains(&role) && name.trim().is_empty() {
                self.problem(format!("a {role} has no name"));
            }
        }
        Ok(())
    }
    fn act(&mut self, s: &Value) -> R<()> {
        let (name, v) = s
            .as_object()
            .unwrap()
            .iter()
            .find(|(k, _)| !["text", "option"].contains(&k.as_str()))
            .unwrap();
        match name.as_str() {
            "click" => self.click(v)?,
            "fill" => self.fill(v, s["text"].as_str().unwrap())?,
            "select" => self.select(v, s["option"].as_str().unwrap())?,
            "press" => self.press(v.as_str().unwrap())?,
            "wait" => self.b.rest(Duration::from_millis(v.as_u64().unwrap()))?,
            "dialog" => self.b.accept = v == "accept",
            "expect" => return self.expect(v),
            // The pictures belong to the first run.
            "shot" if self.keyboard => {}
            "shot" => return self.shot(v.as_str().unwrap()),
            _ => unreachable!(),
        }
        self.settle()
    }
    /// One pass over all parts. An error here ends the whole check.
    fn pass(&mut self, parts: &[Value], entries: &mut Vec<Value>) -> R<()> {
        let run = if self.keyboard { "keyboard" } else { "mouse" };
        let mut last = Value::Null;
        for (i, p) in parts.iter().enumerate() {
            if i == 0 || p["fresh"] == true {
                self.load()?;
                self.audit()?;
            }
            for s in p["steps"].as_array().unwrap() {
                let result = self.act(s);
                // Is the page still there at all?
                let now = self.probe("text()")?;
                let n = entries.len() + 1;
                let mut e = json!({"n":n,"run":run,"part":i+1,"check":p["check"],"step":s,
                    "ok":result.is_ok(),"detail":result.as_ref().err()});
                if now != last {
                    let seen: String = now
                        .as_str()
                        .unwrap_or_default()
                        .chars()
                        .take(6000)
                        .collect();
                    e["page"] = json!(seen);
                    e["live"] = self.probe("live()")?;
                    last = now;
                }
                if s["expect"].is_null() {
                    e["focus"] = self.probe("where()")?;
                }
                if result.is_err() && self.fails < 20 {
                    self.fails += 1;
                    let name = format!("fail-{n}");
                    self.shot(&name)?;
                    e["picture"] = json!(name);
                }
                entries.push(e);
            }
            self.audit()?;
            self.done.push(json!([run, i + 1]));
        }
        Ok(())
    }
}

/// Check `html` with the tester's steps. The trace and the pictures go to `out`.
pub fn run(program: &str, html: &str, steps: &Value, checks: usize, out: &Path) -> R<Value> {
    valid(steps, checks)?;
    let parts = steps["parts"].as_array().unwrap();
    let b = Browser::start(program, html.to_owned(), Duration::from_secs(210))?;
    let mut d = Driver {
        b,
        world: Value::Null,
        keyboard: false,
        size: (0, 0),
        out,
        problems: vec![],
        shots: vec![],
        fails: 0,
        done: vec![],
    };
    let (mut entries, mut about) = (vec![], Value::Null);
    let mut work = |d: &mut Driver| -> R<()> {
        let asked = |name: &str| {
            let all = parts.iter().flat_map(|p| p["steps"].as_array().unwrap());
            all.into_iter().any(|s| s["shot"] == name)
        };
        d.resize((1440, 900))?;
        d.load()?;
        about = d.probe("about_page()")?;
        for name in ["desktop", "mobile"] {
            if !asked(name) {
                d.shot(name)?;
            }
        }
        for w in [390, 1440] {
            d.resize((w, 900))?;
            d.audit()?;
        }
        d.pass(parts, &mut entries)?;
        // A state that was never reached is shown as the page was left.
        for name in &SHOTS[2..] {
            if !d.shots.iter().any(|s| s == name) {
                d.shot(name)?;
                let text = format!("no step asked for the picture {name}");
                entries.push(json!({"n":entries.len()+1,"run":"mouse","check":0,"ok":false,"detail":text,"step":{}}));
            }
        }
        d.keyboard = true;
        d.resize((320, 640))?;
        d.pass(parts, &mut entries)
    };
    let ended = work(&mut d).err();
    let (shots, done) = (d.shots.clone(), d.done.clone());
    let all = parts.iter().enumerate();
    let open: Vec<Value> = all
        .flat_map(|(i, p)| ["mouse", "keyboard"].map(|r| (json!([r, i + 1]), r, p)))
        .filter(|(key, _, _)| !done.contains(key))
        .map(|(_, r, p)| json!({"run":r,"check":p["check"]}))
        .collect();
    let errors = d.b.events.iter().filter(|e| e["kind"] == "script error");
    let mut trace = json!({"tool":TOOL,"browser":d.b.version,"about":about,"scriptErrors":errors.count(),
        "events":d.b.events,"loads":d.b.loads,"problems":d.problems,"shots":shots,
        "entries":entries,"ended":ended,"open":open});
    drop(d);
    let missing: Vec<_> = SHOTS
        .iter()
        .filter(|s| !shots.iter().any(|t| t == *s))
        .collect();
    if !missing.is_empty() {
        trace["replaced"] = json!(missing);
        for html in [html, LOST] {
            if replace(program, html, &missing, out).is_ok() {
                break;
            }
        }
    }
    Ok(trace)
}
/// Pictures that the run could not take any more: the page as it loads, or a
/// note if it does not even do that.
fn replace(program: &str, html: &str, names: &[&&str], out: &Path) -> R<()> {
    let b = Browser::start(program, html.to_owned(), Duration::from_secs(12))?;
    let mut d = Driver {
        b,
        world: Value::Null,
        keyboard: false,
        size: (0, 0),
        out,
        problems: vec![],
        shots: vec![],
        fails: 0,
        done: vec![],
    };
    d.resize((1440, 900))?;
    d.load()?;
    names.iter().try_for_each(|n| d.shot(n))
}
