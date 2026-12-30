//! The primitive value nodes: they hold a value and hand it on.

use crate::nodes::*;
use crate::value::*;
use anyhow::{bail, Result};
use serde_json::{json, Value as Json};

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "PrimitiveInt", def: def_int, run: run_int, stamp: None },
        Spec { name: "PrimitiveFloat", def: def_float, run: run_float, stamp: None },
        Spec { name: "PrimitiveString", def: def_string, run: run_string, stamp: None },
        Spec { name: "PrimitiveStringMultiline", def: def_multiline, run: run_string, stamp: None },
        Spec { name: "PrimitiveBoolean", def: def_bool, run: run_bool, stamp: None },
    ]
}

fn def_int(_: &Env) -> Json {
    D { name: "PrimitiveInt", display: "Int", category: "utils/primitive",
        required: vec![("value", json!(["INT", {"min": -9223372036854775807i64, "max": 9223372036854775807i64, "control_after_generate": true}]))],
        optional: vec![], outputs: vec![("INT", "INT")], output_node: false, description: "" }.json()
}
fn run_int(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Int(i.int("value")?)])
}
fn def_float(_: &Env) -> Json {
    D { name: "PrimitiveFloat", display: "Float", category: "utils/primitive",
        required: vec![("value", json!(["FLOAT", {"min": -1.0e300, "max": 1.0e300}]))],
        optional: vec![], outputs: vec![("FLOAT", "FLOAT")], output_node: false, description: "" }.json()
}
fn run_float(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Float(i.float("value")?)])
}
fn def_string(_: &Env) -> Json {
    D { name: "PrimitiveString", display: "String", category: "utils/primitive",
        required: vec![("value", json!(["STRING", {}]))], optional: vec![], outputs: vec![("STRING", "STRING")], output_node: false, description: "" }.json()
}
fn def_multiline(_: &Env) -> Json {
    D { name: "PrimitiveStringMultiline", display: "String (Multiline)", category: "utils/primitive",
        required: vec![("value", json!(["STRING", {"multiline": true}]))], optional: vec![], outputs: vec![("STRING", "STRING")], output_node: false, description: "" }.json()
}
fn run_string(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Str(i.str("value")?.to_string())])
}
fn def_bool(_: &Env) -> Json {
    D { name: "PrimitiveBoolean", display: "Boolean", category: "utils/primitive",
        required: vec![("value", json!(["BOOLEAN", {}]))], optional: vec![], outputs: vec![("BOOLEAN", "BOOLEAN")], output_node: false, description: "" }.json()
}
fn run_bool(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    match i.get("value")? {
        Value::Bool(b) => NodeOut::v(vec![Value::Bool(*b)]),
        _ => bail!("value is not a boolean"),
    }
}
