//! A CUDA binary for one architecture (`nvcc -cubin`): an ELF whose sections hold each kernel's
//! machine code, its constant banks, module globals, and attributes saying how to launch it.
//! The one relocation handled is a global's 64-bit address stored in a constant bank; anything
//! else against a loaded section is refused.
//!
//! Two layouts are read: `sm_86` (ELF ABI 7) and `sm_120` (ABI 8). On `sm_120` a kernel's shared
//! memory section starts with the 0x400 bytes the hardware keeps, and the code addresses its
//! variables from there.

use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;

const EM_CUDA: u16 = 190;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
/// The shared memory the hardware keeps at the bottom of every block's share on `sm_120`.
const SM120_SHARED_RESERVED: usize = 0x400;
/// A symbol's 64-bit address, added to what is already there.
const R_CUDA_64: u32 = 2;
const SECTION_ALIGN: usize = 256;

// .nv.info attributes
const EIATTR_PARAM_CBANK: u8 = 0x0a;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_KPARAM_INFO: u8 = 0x17;
const EIATTR_REGCOUNT: u8 = 0x2f;
const FORMAT_SIZED: u8 = 0x04;

#[derive(Debug, Clone, Copy)]
pub struct Param {
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    /// Where the code starts in the image, and its length.
    pub code: (usize, usize),
    pub registers: u32,
    /// Stack bytes per thread the compiler asks for.
    pub stack: u32,
    /// Static shared memory in bytes.
    pub shared: usize,
    /// Bytes of constant bank 0: the driver area, then the arguments from `param_base`.
    pub bank0: usize,
    pub param_base: usize,
    /// The arguments in declaration order.
    pub params: Vec<Param>,
    /// Other constant banks the code reads: bank number to (offset in the image, length).
    pub banks: BTreeMap<u32, (usize, usize)>,
}

#[derive(Debug)]
pub struct Cubin {
    /// The architecture it was compiled for: 86 for `sm_86`.
    pub sm: u32,
    /// What has to be in GPU memory: code, constant data and module globals.
    pub image: Vec<u8>,
    /// Where the image holds a 64-bit pointer into itself: (where, the offset it points at).
    /// The loader adds the image's address.
    pub pointers: Vec<(usize, usize)>,
    pub kernels: BTreeMap<String, Kernel>,
}

struct Section<'a> {
    name: String,
    kind: u32,
    link: u32,
    info: u32,
    size: usize,
    data: &'a [u8],
}

fn bytes(b: &[u8], at: usize, n: usize) -> Result<&[u8]> {
    at.checked_add(n).and_then(|end| b.get(at..end)).with_context(|| format!("truncated at {at:#x}+{n:#x}"))
}
fn u16_at(b: &[u8], at: usize) -> Result<u16> { Ok(u16::from_le_bytes(bytes(b, at, 2)?.try_into()?)) }
fn u32_at(b: &[u8], at: usize) -> Result<u32> { Ok(u32::from_le_bytes(bytes(b, at, 4)?.try_into()?)) }
fn u64_at(b: &[u8], at: usize) -> Result<u64> { Ok(u64::from_le_bytes(bytes(b, at, 8)?.try_into()?)) }

fn string(table: &[u8], at: usize) -> Result<String> {
    let rest = table.get(at..).context("string offset out of range")?;
    let end = rest.iter().position(|&c| c == 0).context("unterminated string")?;
    Ok(String::from_utf8_lossy(&rest[..end]).into_owned())
}

fn sections(elf: &[u8]) -> Result<Vec<Section<'_>>> {
    ensure!(bytes(elf, 0, 6)? == b"\x7fELF\x02\x01", "not a little-endian ELF64");
    ensure!(u16_at(elf, 18)? == EM_CUDA, "not a CUDA binary (machine {})", u16_at(elf, 18)?);
    let table = u64_at(elf, 0x28)? as usize;
    let entry = u16_at(elf, 0x3a)? as usize;
    let count = u16_at(elf, 0x3c)? as usize;
    let names = u16_at(elf, 0x3e)? as usize;
    ensure!(entry >= 64 && count > names, "unusable section table");
    let header = |i: usize| bytes(elf, table + i * entry, 64);
    let data = |h: &[u8]| -> Result<&[u8]> {
        // SHT_NOBITS occupies no file bytes
        if u32_at(h, 4)? == 8 { return Ok(&[]); }
        bytes(elf, u64_at(h, 0x18)? as usize, u64_at(h, 0x20)? as usize)
    };
    let strings = data(header(names)?)?;
    (0..count)
        .map(|i| {
            let h = header(i)?;
            Ok(Section {
                name: string(strings, u32_at(h, 0)? as usize)?,
                kind: u32_at(h, 4)?,
                size: u64_at(h, 0x20)? as usize,
                link: u32_at(h, 0x28)?,
                info: u32_at(h, 0x2c)?,
                data: data(h)?,
            })
        })
        .collect()
}

/// The architecture number in the ELF header: its flags carry it in the low byte up to ABI 7
/// and in the second byte from ABI 8.
fn architecture(elf: &[u8]) -> Result<u32> {
    let flags = u32_at(elf, 0x30)?;
    Ok(match bytes(elf, 8, 1)?[0] {
        7 => flags & 0xff,
        8 => (flags >> 8) & 0xff,
        abi => bail!("CUDA ELF ABI {abi} is not one this loader reads"),
    })
}

/// The static shared memory a kernel's code uses, from the size of its section if it has one.
fn static_shared(sm: u32, section: Option<usize>) -> Result<usize> {
    match section {
        Some(size) if sm == 120 => size.checked_sub(SM120_SHARED_RESERVED).context("a shared memory section smaller than the reserved area"),
        size => Ok(size.unwrap_or(0)),
    }
}

/// The records of a `.nv.info` section: (attribute, payload).
fn attributes(mut b: &[u8]) -> Result<Vec<(u8, &[u8])>> {
    let mut out = Vec::new();
    while !b.is_empty() {
        let head = bytes(b, 0, 4)?;
        let (format, attribute) = (head[0], head[1]);
        let (payload, used) = if format == FORMAT_SIZED {
            let n = u16_at(head, 2)? as usize;
            (bytes(b, 4, n)?, 4 + n)
        } else {
            (&head[2..4], 4)
        };
        out.push((attribute, payload));
        b = &b[used..];
    }
    Ok(out)
}

fn symbol_names(sections: &[Section]) -> Result<Vec<String>> {
    let table = sections.iter().find(|s| s.kind == SHT_SYMTAB).context("no symbol table")?;
    let strings = sections.get(table.link as usize).context("symbol table without strings")?.data;
    table.data.chunks_exact(24).map(|s| string(strings, u32_at(s, 0)? as usize)).collect()
}

fn place(image: &mut Vec<u8>, data: &[u8]) -> usize {
    let at = image.len().next_multiple_of(SECTION_ALIGN);
    image.resize(at, 0);
    image.extend_from_slice(data);
    at
}

/// The relocations of the loaded constant banks, as pointers within the image.
fn pointers(sections: &[Section], placed: &BTreeMap<usize, usize>, image: &[u8]) -> Result<Vec<(usize, usize)>> {
    let symbols = sections.iter().find(|s| s.kind == SHT_SYMTAB).context("no symbol table")?.data;
    let mut out = Vec::new();
    for r in sections.iter().filter(|r| r.kind == SHT_REL || r.kind == SHT_RELA) {
        let target = sections.get(r.info as usize).with_context(|| format!("{}: no target section", r.name))?;
        // the others (debug information, call graphs) are not loaded
        if !target.name.starts_with(".nv.constant") && !target.name.starts_with(".nv.global") {
            continue;
        }
        let at = *placed.get(&(r.info as usize)).with_context(|| format!("{}: its target is not loaded", r.name))?;
        // an entry with an addend (`sm_120`) carries it; without one it is what the place holds
        let entry_bytes = if r.kind == SHT_RELA { 24 } else { 16 };
        for entry in r.data.chunks_exact(entry_bytes) {
            let offset = u64_at(entry, 0)? as usize;
            let (symbol, kind) = (u32_at(entry, 12)? as usize, u32_at(entry, 8)?);
            ensure!(kind == R_CUDA_64, "{}: relocation type {kind} is not supported", r.name);
            ensure!(offset.checked_add(8).is_some_and(|end| end <= target.size), "{}: offset {offset:#x} is outside", r.name);
            let section = u16_at(symbols, symbol * 24 + 6)? as usize;
            let base = *placed.get(&section).with_context(|| format!("{}: points into a section that is not loaded", r.name))?;
            let addend = if r.kind == SHT_RELA { u64_at(entry, 16)? } else { u64_at(image, at + offset)? };
            let value = u64_at(symbols, symbol * 24 + 8)?.wrapping_add(addend);
            ensure!(value < sections[section].size as u64, "{}: points outside its section", r.name);
            out.push((at + offset, base + value as usize));
        }
    }
    Ok(out)
}

impl Cubin {
    pub fn parse(elf: &[u8]) -> Result<Self> {
        let sections = sections(elf)?;
        let sm = architecture(elf)?;
        let symbols = symbol_names(&sections)?;
        let named = |name: &str| sections.iter().find(|s| s.name == name);

        // Module-wide records, keyed by the symbol they describe.
        let mut registers = BTreeMap::new();
        let mut stacks = BTreeMap::new();
        if let Some(info) = named(".nv.info") {
            for (attribute, payload) in attributes(info.data)? {
                if attribute == EIATTR_REGCOUNT || attribute == EIATTR_MIN_STACK_SIZE {
                    let name = symbols.get(u32_at(payload, 0)? as usize).context("symbol index out of range")?.clone();
                    let map = if attribute == EIATTR_REGCOUNT { &mut registers } else { &mut stacks };
                    map.insert(name, u32_at(payload, 4)?);
                }
            }
        }

        let mut image = Vec::new();
        // where each section that has been loaded starts in the image, by section number
        let mut placed = BTreeMap::new();
        for (index, s) in sections.iter().enumerate() {
            if s.name.starts_with(".nv.global") && s.size > 0 {
                let at = if s.kind == SHT_NOBITS { place(&mut image, &vec![0; s.size]) } else { place(&mut image, s.data) };
                placed.insert(index, at);
            }
        }
        let mut shared_banks = BTreeMap::new();
        for (index, s) in sections.iter().enumerate() {
            // `.nv.constant<N>` without a kernel suffix is read by every kernel.
            if let Some(Ok(bank)) = s.name.strip_prefix(".nv.constant").map(str::parse::<u32>) {
                let at = place(&mut image, s.data);
                placed.insert(index, at);
                shared_banks.insert(bank, (at, s.data.len()));
            }
        }

        let mut kernels = BTreeMap::new();
        for (index, text) in sections.iter().enumerate() {
            let Some(name) = text.name.strip_prefix(".text.") else { continue };
            // `sm_120` writes an empty relocation section for some kernels
            for r in sections.iter().filter(|r| (r.kind == SHT_REL || r.kind == SHT_RELA) && r.info as usize == index && r.size > 0) {
                bail!("{}: relocations are not supported yet", r.name);
            }
            let bank0 = named(&format!(".nv.constant0.{name}")).with_context(|| format!("{name}: no constant bank 0"))?.size;
            let info = named(&format!(".nv.info.{name}")).with_context(|| format!("{name}: no attributes"))?;
            let mut param_base = None;
            let mut params = BTreeMap::new();
            for (attribute, payload) in attributes(info.data)? {
                match attribute {
                    EIATTR_PARAM_CBANK => param_base = Some(u16_at(payload, 4)? as usize),
                    EIATTR_KPARAM_INFO => {
                        // index u32, ordinal u16, offset u16, then size in bits 31:18
                        let ordinal = u16_at(payload, 4)?;
                        params.insert(ordinal, Param { offset: u16_at(payload, 6)? as usize, size: (u32_at(payload, 8)? >> 18) as usize });
                    }
                    _ => {}
                }
            }
            ensure!(params.keys().enumerate().all(|(i, &o)| i == o as usize), "{name}: parameter ordinals have gaps");
            let params: Vec<Param> = params.into_values().collect();
            let param_base = param_base.with_context(|| format!("{name}: no parameter bank"))?;
            ensure!(params.iter().all(|p| param_base + p.offset + p.size <= bank0), "{name}: a parameter lies outside constant bank 0");

            let mut banks = shared_banks.clone();
            for (index, s) in sections.iter().enumerate() {
                let Some(rest) = s.name.strip_prefix(".nv.constant") else { continue };
                if let Some((bank, kernel)) = rest.split_once('.') {
                    let bank: u32 = bank.parse().with_context(|| format!("section {}", s.name))?;
                    if kernel == name && bank != 0 {
                        let at = place(&mut image, s.data);
                        placed.insert(index, at);
                        banks.insert(bank, (at, s.data.len()));
                    }
                }
            }
            kernels.insert(
                name.to_string(),
                Kernel {
                    code: (place(&mut image, text.data), text.data.len()),
                    registers: *registers.get(name).with_context(|| format!("{name}: no register count"))?,
                    stack: stacks.get(name).copied().unwrap_or(0),
                    shared: static_shared(sm, named(&format!(".nv.shared.{name}")).map(|s| s.size)).with_context(|| name.to_string())?,
                    bank0,
                    param_base,
                    params,
                    banks,
                },
            );
        }
        ensure!(!kernels.is_empty(), "no kernels");
        let pointers = pointers(&sections, &placed, &image)?;
        // The instruction fetcher reads past the end of the last kernel.
        image.resize(image.len().next_multiple_of(4096) + 4096, 0);
        Ok(Cubin { sm, image, pointers, kernels })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fill_kernel() {
        let c = Cubin::parse(include_bytes!("../kernels/fill_sm86.cubin")).unwrap();
        let k = &c.kernels["fill"];
        assert_eq!((k.registers, k.stack, k.shared), (18, 0, 0));
        assert_eq!((k.bank0, k.param_base), (0x174, 0x160));
        let params: Vec<(usize, usize)> = k.params.iter().map(|p| (p.offset, p.size)).collect();
        assert_eq!(params, [(0, 8), (8, 8), (16, 4)]);
        assert_eq!(k.code.1, 0x280);
        assert!(k.banks.is_empty());
        assert!(c.pointers.is_empty());
    }

    /// The same kernels compiled for `sm_120`: the architecture is read from the header, a
    /// kernel's shared memory is counted without the reserved area, and the tables' pointers
    /// come as relocations with addends.
    #[test]
    fn blackwell_cubins() {
        let fill = Cubin::parse(include_bytes!("../kernels/fill_sm120.cubin")).unwrap();
        assert_eq!((fill.sm, Cubin::parse(include_bytes!("../kernels/fill_sm86.cubin")).unwrap().sm), (120, 86));
        let k = &fill.kernels["fill"];
        assert_eq!((k.bank0, k.param_base, k.shared, k.stack), (0x394, 0x380, 0, 0));
        let params: Vec<(usize, usize)> = k.params.iter().map(|p| (p.offset, p.size)).collect();
        assert_eq!(params, [(0, 8), (8, 8), (16, 4)]);
        let dynamic = Cubin::parse(include_bytes!("../kernels/dyn_sm120.cubin")).unwrap();
        assert_eq!((dynamic.kernels["dyn_only"].shared, dynamic.kernels["dyn_static"].shared), (0, 112));
        let table = Cubin::parse(include_bytes!("../kernels/table_sm120.cubin")).unwrap();
        let bank = table.kernels["lookup"].banks[&4];
        assert_eq!(bank.1, 16);
        let places: Vec<usize> = table.pointers.iter().map(|p| p.0).collect();
        assert_eq!(places, [bank.0 + 8, bank.0]);
        let (steps, halves) = (table.pointers[0].1, table.pointers[1].1);
        assert_eq!(steps - halves, 64);
        assert_eq!(table.image[halves + 4..halves + 8], 0.5f32.to_le_bytes());
        assert_eq!(table.image[steps..steps + 4], (-127i32).to_le_bytes());
    }

    #[test]
    fn pointers_to_constant_tables() {
        let c = Cubin::parse(include_bytes!("../kernels/table_sm86.cubin")).unwrap();
        let bank = c.kernels["lookup"].banks[&4];
        assert_eq!(bank.1, 16);
        let places: Vec<usize> = c.pointers.iter().map(|p| p.0).collect();
        assert_eq!(places, [bank.0 + 8, bank.0]);
        // `steps` follows `halves` in the globals
        let (steps, halves) = (c.pointers[0].1, c.pointers[1].1);
        assert_eq!(steps - halves, 64);
        assert_eq!(c.image[halves + 4..halves + 8], 0.5f32.to_le_bytes());
        assert_eq!(c.image[steps..steps + 4], (-127i32).to_le_bytes());
    }
}
