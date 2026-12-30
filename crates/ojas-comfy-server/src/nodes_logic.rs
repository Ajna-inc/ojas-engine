//! Logic, text and number nodes: the switch, the preview-as-text node, the maths expression, string
//! utilities and the resolution picker. The semantics are those of ComfyUI's public node documentation
//! and observed behaviour (recorded in `tests/fixtures/nodes_logic.json`); no ComfyUI code is used.

use crate::nodes::*;
use crate::value::*;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value as Json};

macro_rules! recorded {
    ($n:literal) => {
        |_: &Env| rec($n)
    };
}

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "ComfySwitchNode", def: recorded!("ComfySwitchNode"), run: run_switch, stamp: None },
        Spec { name: "PreviewAny", def: recorded!("PreviewAny"), run: run_preview_any, stamp: None },
        Spec { name: "ComfyMathExpression", def: recorded!("ComfyMathExpression"), run: run_math, stamp: None },
        Spec { name: "ComfyNumberConvert", def: recorded!("ComfyNumberConvert"), run: run_convert, stamp: None },
        Spec { name: "StringConcatenate", def: recorded!("StringConcatenate"), run: run_concat, stamp: None },
        Spec { name: "StringReplace", def: recorded!("StringReplace"), run: run_replace, stamp: None },
        Spec { name: "StringSubstring", def: recorded!("StringSubstring"), run: run_substring, stamp: None },
        Spec { name: "StringLength", def: recorded!("StringLength"), run: run_length, stamp: None },
        Spec { name: "StringTrim", def: recorded!("StringTrim"), run: run_trim, stamp: None },
        Spec { name: "StringContains", def: recorded!("StringContains"), run: run_contains, stamp: None },
        Spec { name: "StringCompare", def: recorded!("StringCompare"), run: run_compare, stamp: None },
        Spec { name: "JsonExtractString", def: recorded!("JsonExtractString"), run: run_json_extract, stamp: None },
        Spec { name: "CustomCombo", def: recorded!("CustomCombo"), run: run_custom_combo, stamp: None },
        Spec { name: "ResolutionSelector", def: recorded!("ResolutionSelector"), run: run_resolution, stamp: None },
        Spec { name: "SaveText", def: recorded!("SaveText"), run: run_save_text, stamp: None },
    ]
}

fn run_switch(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let on = match i.get("switch")? {
        Value::Bool(b) => *b,
        Value::Int(n) => *n != 0,
        _ => bail!("switch is not a boolean"),
    };
    let key = if on { "on_true" } else { "on_false" };
    match i.0.get(key) {
        Some(v) => NodeOut::v(vec![v.clone()]),
        None => bail!("the switch is {} and its {key} input is not connected", if on { "on" } else { "off" }),
    }
}

/// What a value reads as text: a string as it is, a number or a boolean as its literal, a picture or
/// a latent as a one-line description of its shape.
pub fn text_of_value(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 { format!("{f:.1}") } else { f.to_string() }
        }
        Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
        Value::Image(i) | Value::Mask(i) => format!("<{} {}x{}x{}x{}>", v.type_name(), i.b, i.h, i.w, i.c),
        Value::Latent(l) => format!("<LATENT {}x{}x{}x{}x{}>", l.b, l.c, l.t, l.h, l.w),
        Value::Video(x) => format!("<VIDEO {} frames at {} fps>", x.frames.b, x.fps),
        Value::Audio(a) => format!("<AUDIO {} channels, {} samples at {} Hz>", a.channels, a.samples, a.rate),
        other => format!("<{}>", other.type_name()),
    }
}

fn run_preview_any(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let t = text_of_value(i.get("source")?);
    Ok(NodeOut { values: vec![Value::Str(t.clone())], ui: Some(json!({"text": [t]})) })
}

// ---- the maths expression --------------------------------------------------------------------

/// A Python-style expression over numbers: `+ - * / // % **`, comparisons, `and or not`, `x if c else y`,
/// the variables `a`..`z` and the usual functions. Every value is a float; a boolean is 1 or 0.
pub fn eval_expression(src: &str, vars: &std::collections::HashMap<String, f64>) -> Result<f64> {
    struct P<'a> {
        s: &'a [u8],
        p: usize,
        vars: &'a std::collections::HashMap<String, f64>,
    }
    impl P<'_> {
        fn ws(&mut self) {
            while self.p < self.s.len() && self.s[self.p].is_ascii_whitespace() {
                self.p += 1;
            }
        }
        fn eat(&mut self, t: &str) -> bool {
            self.ws();
            if self.s[self.p..].starts_with(t.as_bytes()) {
                self.p += t.len();
                true
            } else {
                false
            }
        }
        fn word(&mut self, w: &str) -> bool {
            self.ws();
            let n = w.len();
            if self.s[self.p..].starts_with(w.as_bytes()) && !self.s.get(self.p + n).map_or(false, |c| c.is_ascii_alphanumeric() || *c == b'_') {
                self.p += n;
                true
            } else {
                false
            }
        }
        fn ternary(&mut self) -> Result<f64> {
            let a = self.or()?;
            if self.word("if") {
                let c = self.or()?;
                ensure!(self.word("else"), "an 'if' without 'else'");
                let b = self.ternary()?;
                return Ok(if c != 0.0 { a } else { b });
            }
            Ok(a)
        }
        fn or(&mut self) -> Result<f64> {
            let mut a = self.and()?;
            while self.word("or") {
                let b = self.and()?;
                a = if a != 0.0 { a } else { b };
            }
            Ok(a)
        }
        fn and(&mut self) -> Result<f64> {
            let mut a = self.not()?;
            while self.word("and") {
                let b = self.not()?;
                a = if a == 0.0 { a } else { b };
            }
            Ok(a)
        }
        fn not(&mut self) -> Result<f64> {
            if self.word("not") {
                return Ok((self.not()? == 0.0) as i32 as f64);
            }
            self.cmp()
        }
        // | ^ & << >> work on integers, below the comparisons and above the sums, as in Python
        fn bit_or(&mut self) -> Result<f64> {
            let mut a = self.bit_xor()?;
            loop {
                self.ws();
                if self.s[self.p..].starts_with(b"|") && !self.s[self.p..].starts_with(b"||") {
                    self.p += 1;
                    a = ((a as i64) | (self.bit_xor()? as i64)) as f64;
                } else {
                    return Ok(a);
                }
            }
        }
        fn bit_xor(&mut self) -> Result<f64> {
            let mut a = self.bit_and()?;
            while self.eat("^") {
                a = ((a as i64) ^ (self.bit_and()? as i64)) as f64;
            }
            Ok(a)
        }
        fn bit_and(&mut self) -> Result<f64> {
            let mut a = self.shift()?;
            while self.eat("&") {
                a = ((a as i64) & (self.shift()? as i64)) as f64;
            }
            Ok(a)
        }
        fn shift(&mut self) -> Result<f64> {
            let mut a = self.sum()?;
            loop {
                if self.eat("<<") {
                    let b = self.sum()? as i64;
                    ensure!((0..63).contains(&b), "a shift by {b}");
                    a = ((a as i64) << b) as f64;
                } else if self.eat(">>") {
                    let b = self.sum()? as i64;
                    ensure!((0..63).contains(&b), "a shift by {b}");
                    a = ((a as i64) >> b) as f64;
                } else {
                    return Ok(a);
                }
            }
        }
        fn cmp(&mut self) -> Result<f64> {
            let mut a = self.bit_or()?;
            let mut result = 1.0;
            let mut any = false;
            loop {
                self.ws();
                // a shift operator is not a comparison, and the shifts were read before this point
                let op = ["<=", ">=", "==", "!=", "<", ">"].iter().find(|o| self.s[self.p..].starts_with(o.as_bytes())).copied();
                let Some(op) = op else { break };
                self.p += op.len();
                let b = self.bit_or()?;
                let ok = match op {
                    "<=" => a <= b,
                    ">=" => a >= b,
                    "==" => a == b,
                    "!=" => a != b,
                    "<" => a < b,
                    _ => a > b,
                };
                if !ok {
                    result = 0.0;
                }
                any = true;
                a = b;
            }
            if any { Ok(result) } else { Ok(a) }
        }
        fn sum(&mut self) -> Result<f64> {
            let mut a = self.term()?;
            loop {
                if self.eat("+") {
                    a += self.term()?;
                } else if self.eat("-") {
                    a -= self.term()?;
                } else {
                    return Ok(a);
                }
            }
        }
        fn term(&mut self) -> Result<f64> {
            let mut a = self.unary()?;
            loop {
                self.ws();
                if self.s[self.p..].starts_with(b"//") {
                    self.p += 2;
                    let b = self.unary()?;
                    ensure!(b != 0.0, "division by zero");
                    a = (a / b).floor();
                } else if self.s[self.p..].starts_with(b"**") {
                    return Ok(a);
                } else if self.eat("*") {
                    a *= self.unary()?;
                } else if self.eat("/") {
                    let b = self.unary()?;
                    ensure!(b != 0.0, "division by zero");
                    a /= b;
                } else if self.eat("%") {
                    let b = self.unary()?;
                    ensure!(b != 0.0, "modulo by zero");
                    a = a - b * (a / b).floor();
                } else {
                    return Ok(a);
                }
            }
        }
        fn unary(&mut self) -> Result<f64> {
            if self.eat("-") {
                return Ok(-self.unary()?);
            }
            if self.eat("+") {
                return self.unary();
            }
            self.power()
        }
        fn power(&mut self) -> Result<f64> {
            let a = self.atom()?;
            if self.eat("**") {
                let b = self.unary()?;
                return Ok(a.powf(b));
            }
            Ok(a)
        }
        fn atom(&mut self) -> Result<f64> {
            self.ws();
            ensure!(self.p < self.s.len(), "the expression ends early");
            let c = self.s[self.p];
            if c == b'(' {
                self.p += 1;
                let v = self.ternary()?;
                ensure!(self.eat(")"), "a '(' without ')'");
                return Ok(v);
            }
            if c.is_ascii_digit() || c == b'.' {
                let st = self.p;
                while self.p < self.s.len() && (self.s[self.p].is_ascii_digit() || self.s[self.p] == b'.') {
                    self.p += 1;
                }
                if self.p < self.s.len() && (self.s[self.p] == b'e' || self.s[self.p] == b'E') {
                    let save = self.p;
                    self.p += 1;
                    if self.p < self.s.len() && (self.s[self.p] == b'+' || self.s[self.p] == b'-') {
                        self.p += 1;
                    }
                    if self.p < self.s.len() && self.s[self.p].is_ascii_digit() {
                        while self.p < self.s.len() && self.s[self.p].is_ascii_digit() {
                            self.p += 1;
                        }
                    } else {
                        self.p = save;
                    }
                }
                return std::str::from_utf8(&self.s[st..self.p])?.parse::<f64>().map_err(|e| anyhow!("a number: {e}"));
            }
            if c.is_ascii_alphabetic() || c == b'_' {
                let st = self.p;
                while self.p < self.s.len() && (self.s[self.p].is_ascii_alphanumeric() || self.s[self.p] == b'_') {
                    self.p += 1;
                }
                let name = std::str::from_utf8(&self.s[st..self.p])?.to_string();
                if self.eat("(") {
                    let mut args = vec![];
                    if !self.eat(")") {
                        loop {
                            args.push(self.ternary()?);
                            if self.eat(")") {
                                break;
                            }
                            ensure!(self.eat(","), "a ',' or ')' in the arguments of {name}");
                        }
                    }
                    return call(&name, &args);
                }
                return match name.as_str() {
                    "True" => Ok(1.0),
                    "False" => Ok(0.0),
                    "pi" => Ok(std::f64::consts::PI),
                    "e" if !self.vars.contains_key("e") => Ok(std::f64::consts::E),
                    _ => self.vars.get(&name).copied().ok_or_else(|| anyhow!("the name '{name}' is not defined")),
                };
            }
            bail!("unexpected '{}' in the expression", c as char)
        }
    }
    fn call(name: &str, a: &[f64]) -> Result<f64> {
        let one = |f: fn(f64) -> f64| -> Result<f64> {
            ensure!(a.len() == 1, "{name} takes one argument");
            Ok(f(a[0]))
        };
        match name {
            "abs" => one(f64::abs),
            "floor" => one(f64::floor),
            "ceil" => one(f64::ceil),
            "sqrt" => one(f64::sqrt),
            "sin" => one(f64::sin),
            "cos" => one(f64::cos),
            "tan" => one(f64::tan),
            "asin" => one(f64::asin),
            "acos" => one(f64::acos),
            "atan" => one(f64::atan),
            "exp" => one(f64::exp),
            "log2" => one(f64::log2),
            "log10" => one(f64::log10),
            "float" => one(|x| x),
            "int" | "trunc" => one(f64::trunc),
            "bool" => one(|x| (x != 0.0) as i32 as f64),
            "round" => {
                ensure!(a.len() == 1 || a.len() == 2, "round takes one or two arguments");
                let n = a.get(1).copied().unwrap_or(0.0);
                let m = 10f64.powf(n);
                Ok(round_half_even(a[0] * m) / m)
            }
            "log" => {
                ensure!(a.len() == 1 || a.len() == 2, "log takes one or two arguments");
                Ok(if a.len() == 2 { a[0].ln() / a[1].ln() } else { a[0].ln() })
            }
            "pow" => {
                ensure!(a.len() == 2, "pow takes two arguments");
                Ok(a[0].powf(a[1]))
            }
            "atan2" => {
                ensure!(a.len() == 2, "atan2 takes two arguments");
                Ok(a[0].atan2(a[1]))
            }
            "min" => a.iter().copied().reduce(f64::min).ok_or_else(|| anyhow!("min of nothing")),
            "max" => a.iter().copied().reduce(f64::max).ok_or_else(|| anyhow!("max of nothing")),
            "sum" => Ok(a.iter().sum()),
            _ => bail!("the function '{name}' is not defined"),
        }
    }
    let mut p = P { s: src.as_bytes(), p: 0, vars };
    let v = p.ternary()?;
    p.ws();
    ensure!(p.p == p.s.len(), "unexpected '{}' in the expression", &src[p.p..]);
    ensure!(v.is_finite(), "the result is not a finite number");
    Ok(v)
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

fn run_math(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let mut vars = std::collections::HashMap::new();
    for (k, v) in &i.0 {
        if let Some(name) = k.strip_prefix("values.") {
            let x = match v {
                Value::Int(n) => *n as f64,
                Value::Float(f) => *f,
                Value::Bool(b) => *b as i32 as f64,
                other => bail!("the value {name} is a {}, not a number", other.type_name()),
            };
            vars.insert(name.to_string(), x);
        }
    }
    let r = eval_expression(i.str("expression")?, &vars)?;
    NodeOut::v(vec![Value::Float(r), Value::Int(r.trunc() as i64), Value::Bool(r != 0.0)])
}

fn run_convert(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let x = match i.get("value")? {
        Value::Int(n) => *n as f64,
        Value::Float(f) => *f,
        Value::Bool(b) => *b as i32 as f64,
        Value::Str(s) => s.trim().parse::<f64>().map_err(|_| anyhow!("Cannot convert string to number: '{s}'"))?,
        other => bail!("a {} is not a number", other.type_name()),
    };
    NodeOut::v(vec![Value::Float(x), Value::Int(x.trunc() as i64)])
}

// ---- strings ---------------------------------------------------------------------------------

fn run_concat(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Str(format!("{}{}{}", i.str("string_a")?, i.str("delimiter")?, i.str("string_b")?))])
}
fn run_replace(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let find = i.str("find")?;
    let s = i.str("string")?;
    NodeOut::v(vec![Value::Str(s.replace(find, i.str("replace")?))])
}
fn run_substring(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // a slice by characters, with the end and negative positions counted as a Python slice does
    let chars: Vec<char> = i.str("string")?.chars().collect();
    let n = chars.len() as i64;
    let fix = |x: i64| if x < 0 { (n + x).max(0) } else { x.min(n) };
    let (a, b) = (fix(i.int("start")?), fix(i.int("end")?));
    NodeOut::v(vec![Value::Str(if a < b { chars[a as usize..b as usize].iter().collect() } else { String::new() })])
}
fn run_length(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Int(i.str("string")?.chars().count() as i64)])
}
fn run_trim(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let s = i.str("string")?;
    NodeOut::v(vec![Value::Str(match i.str("mode")? {
        "Left" => s.trim_start(),
        "Right" => s.trim_end(),
        _ => s.trim(),
    }.to_string())])
}
fn flag(i: &Inputs, k: &str) -> bool {
    matches!(i.0.get(k), Some(Value::Bool(true)))
}
fn run_contains(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (s, sub) = (i.str("string")?, i.str("substring")?);
    let r = if flag(i, "case_sensitive") { s.contains(sub) } else { s.to_lowercase().contains(&sub.to_lowercase()) };
    NodeOut::v(vec![Value::Bool(r)])
}
fn run_compare(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (a, b) = (i.str("string_a")?, i.str("string_b")?);
    let (a, b) = if flag(i, "case_sensitive") { (a.to_string(), b.to_string()) } else { (a.to_lowercase(), b.to_lowercase()) };
    NodeOut::v(vec![Value::Bool(match i.str("mode")? {
        "Starts With" => a.starts_with(&b),
        "Ends With" => a.ends_with(&b),
        _ => a == b,
    })])
}
fn run_json_extract(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let j: Json = serde_json::from_str(i.str("json_string")?).map_err(|e| anyhow!("not JSON: {e}"))?;
    let v = j.get(i.str("key")?).ok_or_else(|| anyhow!("the key '{}' is not in the JSON", i.str("key").unwrap_or("")))?;
    NodeOut::v(vec![Value::Str(match v {
        Json::String(s) => s.clone(),
        other => other.to_string(),
    })])
}
fn run_custom_combo(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // the choice and the position of the option it names among the node's own `optionN` widgets
    let choice = i.str("choice")?;
    let mut opts: Vec<(usize, String)> = i.0.iter().filter_map(|(k, v)| match (k.strip_prefix("option").and_then(|n| n.parse::<usize>().ok()), v) {
        (Some(n), Value::Str(s)) => Some((n, s.clone())),
        _ => None,
    }).collect();
    opts.sort();
    let _ = ctx;
    let idx = match i.0.get("index") {
        Some(Value::Int(n)) => *n as usize,
        _ => opts.iter().position(|(_, s)| s == choice).unwrap_or(0),
    };
    NodeOut::v(vec![Value::Str(choice.to_string()), Value::Int(idx as i64)])
}

fn run_resolution(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // "W:H (name)" at a total of `megapixels` x 1024 x 1024 pixels, each side to the nearest multiple
    let ar = i.str("aspect_ratio")?;
    let ratio = ar.split_whitespace().next().unwrap_or("1:1");
    let (rw, rh) = ratio.split_once(':').and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?))).ok_or_else(|| anyhow!("an aspect ratio '{ar}'"))?;
    let (mp, m) = (i.float("megapixels")?, i.int("multiple")? as f64);
    let total = mp * 1024.0 * 1024.0;
    let side = |x: f64| ((x / m).round_ties_even() * m) as i64;
    NodeOut::v(vec![Value::Int(side((total * rw / rh).sqrt())), Value::Int(side((total * rh / rw).sqrt()))])
}

fn run_save_text(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (text, prefix, format) = (i.str("text")?, i.str("filename_prefix")?, i.str("format")?);
    ensure!(!prefix.contains(".."), "a prefix with '..'");
    ensure!(["txt", "csv", "md", "json"].contains(&format), "the format '{format}'");
    let (sub, base) = match prefix.rsplit_once('/') {
        Some((s, b)) => (s.to_string(), b.to_string()),
        None => (String::new(), prefix.to_string()),
    };
    let dir = ctx.env.output.join(&sub);
    std::fs::create_dir_all(&dir)?;
    let counter = crate::nodes::next_counter(&dir, &base);
    let name = format!("{base}_{counter:05}.{format}");
    std::fs::write(dir.join(&name), text)?;
    Ok(NodeOut { values: vec![Value::Str(text.to_string())], ui: Some(json!({"text": [text], "files": [{"filename": name, "subfolder": sub, "type": "output"}]})) })
}
