//! A small regular-expression matcher for the text-normalisation tables.
//!
//! The rules a translation model's text goes through before and after the
//! model are published as lists of substitutions; keeping them as lists here
//! needs a matcher with the same reading of each pattern: leftmost match,
//! alternatives in order, greedy repetition, groups, look-ahead and one-
//! character look-behind.
//!
//! Matching backtracks over a compiled program but visits each (instruction,
//! position) pair at most once, so the time on any input is bounded by pattern
//! size × text length: a request cannot make a pattern run away. There are no
//! back-references, which is what makes that pruning exact.

use unicode_general_category::{get_general_category, GeneralCategory as G};

/// A named character set.
type Set = fn(char) -> bool;

fn digit(c: char) -> bool { c.is_ascii_digit() || (!c.is_ascii() && get_general_category(c) == G::DecimalNumber) }
fn space(c: char) -> bool { c.is_whitespace() }
fn not_space(c: char) -> bool { !c.is_whitespace() }
fn alpha(c: char) -> bool { c.is_alphabetic() }
fn alnum(c: char) -> bool { c.is_alphabetic() || digit(c) }
fn lower(c: char) -> bool { c.is_lowercase() }
/// A word character: letters, marks, decimal digits, connectors and the two joiners.
fn word(c: char) -> bool {
    if c.is_ascii() { return c.is_ascii_alphanumeric() || c == '_'; }
    c.is_alphabetic() || matches!(c, '\u{200C}' | '\u{200D}') || matches!(get_general_category(c),
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark | G::DecimalNumber | G::ConnectorPunctuation)
}
fn number(c: char) -> bool {
    c.is_ascii_digit() || (!c.is_ascii() && matches!(get_general_category(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber))
}
fn currency(c: char) -> bool { get_general_category(c) == G::CurrencySymbol }
fn symbol(c: char) -> bool { get_general_category(c) == G::OtherSymbol }

/// Vowel-killer and dot-below signs: marks that bind the letters around them
/// into one written unit, so a tokeniser must not split at them.
const JOINERS: &[char] = &[
    '\u{094D}', '\u{09CD}', '\u{0A4D}', '\u{0ACD}', '\u{0B4D}', '\u{0BCD}', '\u{0C4D}', '\u{0CCD}', '\u{0D3B}', '\u{0D3C}',
    '\u{0D4D}', '\u{0EBA}', '\u{1039}', '\u{1714}', '\u{1BAB}', '\u{A8C4}', '\u{A8F3}', '\u{A8F4}', '\u{A953}', '\u{AAF6}',
    '\u{10A3F}', '\u{11046}', '\u{110B9}', '\u{11133}', '\u{111C0}', '\u{11235}', '\u{112EA}', '\u{1134D}', '\u{11442}',
    '\u{114C2}', '\u{115BF}', '\u{1163F}', '\u{116B6}', '\u{11839}', '\u{119E0}', '\u{11A34}', '\u{11C3F}', '\u{11D45}',
    '\u{11D97}', '\u{0DCA}',
    '\u{093C}', '\u{09BC}', '\u{0A3C}', '\u{0ABC}', '\u{0AFD}', '\u{0AFE}', '\u{0AFF}', '\u{0B3C}', '\u{0CBC}', '\u{1C37}',
    '\u{110BA}', '\u{11173}', '\u{111CA}', '\u{11236}', '\u{112E9}', '\u{1133C}', '\u{11446}', '\u{114C3}', '\u{115C0}',
    '\u{116B7}', '\u{1183A}', '\u{11D42}', '\u{1E94A}',
];
fn joiner(c: char) -> bool { !c.is_ascii() && JOINERS.contains(&c) }

/// `\p{Name}` sets.
const NAMED: &[(&str, Set)] = &[
    ("Alpha", alpha), ("Alnum", alnum), ("N", number), ("Lower", lower), ("Sc", currency), ("So", symbol), ("Joiner", joiner),
];

enum Item {
    Range(char, char),
    Set(Set),
}

struct Class {
    negated: bool,
    items: Vec<Item>,
}

impl Class {
    fn has(&self, c: char) -> bool {
        self.negated != self.items.iter().any(|i| match i {
            Item::Range(a, b) => (*a..=*b).contains(&c),
            Item::Set(f) => f(c),
        })
    }
}

enum Node {
    Char(char),
    Any,
    Class(usize),
    Cat(Vec<Node>),
    Alt(Vec<Node>),
    /// At least `.1` and at most `.2` times, as many as possible.
    Repeat(Box<Node>, usize, Option<usize>),
    /// A capturing group and its number.
    Group(Box<Node>, usize),
    Start,
    End,
    Boundary,
    /// A sub-pattern that must (or must not) match ahead of or behind the position.
    Look { pattern: usize, ahead: bool, negated: bool },
}

#[derive(Clone, Copy)]
enum Inst {
    Char(char),
    Any,
    Class(usize),
    /// Try the first branch, then the second.
    Split(usize, usize),
    Jump(usize),
    Save(usize),
    Start,
    End,
    Boundary,
    Look { pattern: usize, ahead: bool, negated: bool },
    Match,
}

pub struct Pattern {
    prog: Vec<Inst>,
    classes: Vec<Class>,
    /// Sub-patterns of look-arounds, and the width of each look-behind.
    looks: Vec<(Pattern, usize)>,
    groups: usize,
    /// The length of every match, when all have the same.
    width: Option<usize>,
}

/// The spans of a match: the whole of it, then each group.
pub type Captures = Vec<Option<(usize, usize)>>;

struct Parser<'a> {
    src: &'a [char],
    at: usize,
    classes: Vec<Class>,
    looks: Vec<(Pattern, usize)>,
    groups: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> { self.src.get(self.at).copied() }

    fn eat(&mut self, c: char) -> bool {
        let hit = self.peek() == Some(c);
        if hit { self.at += 1; }
        hit
    }

    fn next(&mut self) -> char {
        let c = self.peek().unwrap_or_else(|| panic!("pattern {:?} ends early", self.src.iter().collect::<String>()));
        self.at += 1;
        c
    }

    fn alternatives(&mut self) -> Node {
        let mut branches = vec![self.sequence()];
        while self.eat('|') { branches.push(self.sequence()); }
        if branches.len() == 1 { branches.pop().expect("one branch") } else { Node::Alt(branches) }
    }

    fn sequence(&mut self) -> Node {
        let mut parts = Vec::new();
        while !matches!(self.peek(), None | Some('|') | Some(')')) {
            let atom = self.atom();
            parts.push(self.repeated(atom));
        }
        Node::Cat(parts)
    }

    fn repeated(&mut self, mut node: Node) -> Node {
        loop {
            let (min, max) = match self.peek() {
                Some('*') => (0, None),
                Some('+') => (1, None),
                Some('?') => (0, Some(1)),
                Some('{') if self.src.get(self.at + 1).is_some_and(char::is_ascii_digit) => {
                    self.at += 1;
                    let min = self.count();
                    let max = if self.eat(',') { (self.peek() != Some('}')).then(|| self.count()) } else { Some(min) };
                    assert!(self.peek() == Some('}'), "an unclosed repeat count");
                    (min, max)
                }
                _ => return node,
            };
            self.at += 1;
            node = Node::Repeat(Box::new(node), min, max);
        }
    }

    fn count(&mut self) -> usize {
        let mut n = 0;
        while let Some(d) = self.peek().and_then(|c| c.to_digit(10)) {
            n = n * 10 + d as usize;
            self.at += 1;
        }
        n
    }

    /// A set named by an escape letter, when the letter names one.
    fn set(&mut self, letter: char) -> Option<Set> {
        Some(match letter {
            'd' => digit,
            'w' => word,
            's' => space,
            'S' => not_space,
            'p' => {
                assert!(self.eat('{'), "\\p needs a {{name}}");
                let start = self.at;
                while self.next() != '}' {}
                let name: String = self.src[start..self.at - 1].iter().collect();
                NAMED.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no character set named {name}")).1
            }
            _ => return None,
        })
    }

    fn literal(letter: char) -> char {
        match letter {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            c => {
                assert!(!c.is_ascii_alphanumeric(), "the escape \\{c} is not known");
                c
            }
        }
    }

    fn class(&mut self) -> Node {
        let negated = self.eat('^');
        let mut items = Vec::new();
        loop {
            let c = self.next();
            let lo = match c {
                ']' => break,
                '\\' => {
                    let letter = self.next();
                    match self.set(letter) {
                        Some(set) => {
                            items.push(Item::Set(set));
                            continue;
                        }
                        None => Self::literal(letter),
                    }
                }
                c => c,
            };
            let ranged = self.peek() == Some('-') && self.src.get(self.at + 1).is_some_and(|c| *c != ']');
            let hi = if ranged {
                self.at += 1;
                match self.next() {
                    '\\' => Self::literal(self.next()),
                    c => c,
                }
            } else { lo };
            items.push(Item::Range(lo, hi));
        }
        self.classes.push(Class { negated, items });
        Node::Class(self.classes.len() - 1)
    }

    fn group(&mut self) -> Node {
        if !self.eat('?') {
            self.groups += 1;
            let number = self.groups;
            let inner = self.alternatives();
            return Node::Group(Box::new(inner), number);
        }
        let behind = self.eat('<');
        let negated = match self.next() {
            ':' if !behind => return self.alternatives(),
            '=' => false,
            '!' => true,
            c => panic!("the group kind (?{c} is not known"),
        };
        // A look-around is its own pattern, run where the outer match stands.
        let start = self.at;
        let mut depth = 1;
        while depth > 0 {
            match self.next() {
                '\\' => { self.at += 1; }
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
        }
        self.at -= 1;
        let inner: String = self.src[start..self.at].iter().collect();
        let pattern = Pattern::new(&inner);
        let width = if behind {
            pattern.width.unwrap_or_else(|| panic!("the look-behind {inner:?} has no fixed width"))
        } else { 0 };
        self.looks.push((pattern, width));
        Node::Look { pattern: self.looks.len() - 1, ahead: !behind, negated }
    }

    fn atom(&mut self) -> Node {
        match self.next() {
            '(' => {
                let node = self.group();
                assert!(self.eat(')'), "an unclosed group");
                node
            }
            '[' => self.class(),
            '.' => Node::Any,
            '^' => Node::Start,
            '$' => Node::End,
            '\\' => {
                let letter = self.next();
                if letter == 'b' { return Node::Boundary; }
                match self.set(letter) {
                    Some(set) => {
                        self.classes.push(Class { negated: false, items: vec![Item::Set(set)] });
                        Node::Class(self.classes.len() - 1)
                    }
                    None => Node::Char(Self::literal(letter)),
                }
            }
            c => Node::Char(c),
        }
    }
}

fn emit(node: &Node, prog: &mut Vec<Inst>) {
    match node {
        Node::Char(c) => prog.push(Inst::Char(*c)),
        Node::Any => prog.push(Inst::Any),
        Node::Class(i) => prog.push(Inst::Class(*i)),
        Node::Start => prog.push(Inst::Start),
        Node::End => prog.push(Inst::End),
        Node::Boundary => prog.push(Inst::Boundary),
        Node::Look { pattern, ahead, negated } => prog.push(Inst::Look { pattern: *pattern, ahead: *ahead, negated: *negated }),
        Node::Cat(parts) => for p in parts { emit(p, prog); },
        Node::Alt(branches) => {
            let mut exits = Vec::new();
            for (i, b) in branches.iter().enumerate() {
                if i + 1 == branches.len() {
                    emit(b, prog);
                    break;
                }
                let split = prog.len();
                prog.push(Inst::Jump(0));
                emit(b, prog);
                exits.push(prog.len());
                prog.push(Inst::Jump(0));
                prog[split] = Inst::Split(split + 1, prog.len());
            }
            let end = prog.len();
            for e in exits { prog[e] = Inst::Jump(end); }
        }
        Node::Repeat(inner, min, max) => {
            for _ in 0..*min { emit(inner, prog); }
            match max {
                None => {
                    let split = prog.len();
                    prog.push(Inst::Jump(0));
                    emit(inner, prog);
                    prog.push(Inst::Jump(split));
                    prog[split] = Inst::Split(split + 1, prog.len());
                }
                Some(max) => {
                    let mut splits = Vec::new();
                    for _ in *min..*max {
                        splits.push(prog.len());
                        prog.push(Inst::Jump(0));
                        emit(inner, prog);
                    }
                    let end = prog.len();
                    for s in splits { prog[s] = Inst::Split(s + 1, end); }
                }
            }
        }
        Node::Group(inner, number) => {
            prog.push(Inst::Save(2 * number));
            emit(inner, prog);
            prog.push(Inst::Save(2 * number + 1));
        }
    }
}

/// The number of characters a node matches, when every match has the same.
fn node_width(node: &Node) -> Option<usize> {
    match node {
        Node::Char(_) | Node::Any | Node::Class(_) => Some(1),
        Node::Start | Node::End | Node::Boundary | Node::Look { .. } => Some(0),
        Node::Cat(parts) => parts.iter().map(node_width).sum(),
        Node::Alt(branches) => {
            let first = node_width(&branches[0])?;
            branches.iter().all(|b| node_width(b) == Some(first)).then_some(first)
        }
        Node::Repeat(inner, min, max) => (Some(*min) == *max).then(|| node_width(inner).map(|w| w * min)).flatten(),
        Node::Group(inner, _) => node_width(inner),
    }
}

/// What is on the backtracking stack: a state to try, or a capture to put back.
enum Job {
    Try(usize, usize),
    Restore(usize, Option<usize>),
}

impl Pattern {
    /// Compile a pattern. The patterns are fixed tables, so a malformed one is a bug and panics.
    pub fn new(src: &str) -> Pattern {
        let chars: Vec<char> = src.chars().collect();
        let mut p = Parser { src: &chars, at: 0, classes: Vec::new(), looks: Vec::new(), groups: 0 };
        let tree = p.alternatives();
        assert!(p.at == chars.len(), "an unmatched ) in pattern {src:?}");
        let mut prog = vec![Inst::Save(0)];
        emit(&tree, &mut prog);
        prog.extend([Inst::Save(1), Inst::Match]);
        Pattern { prog, classes: p.classes, looks: p.looks, groups: p.groups, width: node_width(&tree) }
    }

    fn visited(&self, text: &[char]) -> Vec<u64> { vec![0; (self.prog.len() * (text.len() + 1)).div_ceil(64)] }

    /// Match from `start` exactly; with `end`, only a match that stops there counts.
    fn run(&self, text: &[char], start: usize, end: Option<usize>, visited: &mut [u64], caps: &mut [Option<usize>]) -> bool {
        let n = text.len();
        let mut stack = vec![Job::Try(0, start)];
        while let Some(job) = stack.pop() {
            let (mut pc, mut pos) = match job {
                Job::Try(pc, pos) => (pc, pos),
                Job::Restore(slot, old) => {
                    caps[slot] = old;
                    continue;
                }
            };
            loop {
                // A state that failed once fails again: nothing but the position decides what follows.
                let bit = pc * (n + 1) + pos;
                if visited[bit / 64] >> (bit % 64) & 1 == 1 { break; }
                visited[bit / 64] |= 1 << (bit % 64);
                let here = text.get(pos).copied();
                let step = match self.prog[pc] {
                    Inst::Char(c) => here == Some(c),
                    Inst::Any => here.is_some_and(|c| c != '\n'),
                    Inst::Class(i) => here.is_some_and(|c| self.classes[i].has(c)),
                    Inst::Split(first, second) => {
                        stack.push(Job::Try(second, pos));
                        pc = first;
                        continue;
                    }
                    Inst::Jump(to) => {
                        pc = to;
                        continue;
                    }
                    Inst::Save(slot) => {
                        stack.push(Job::Restore(slot, caps[slot]));
                        caps[slot] = Some(pos);
                        pc += 1;
                        continue;
                    }
                    Inst::Match => {
                        if end.is_none_or(|e| e == pos) { return true; }
                        break;
                    }
                    zero_width => {
                        let holds = match zero_width {
                            Inst::Start => pos == 0,
                            Inst::End => pos == n,
                            Inst::Boundary => (pos > 0 && word(text[pos - 1])) != here.is_some_and(word),
                            Inst::Look { pattern, ahead, negated } => {
                                let (inner, width) = &self.looks[pattern];
                                let hit = if ahead { inner.matches(text, pos, None) }
                                          else { pos >= *width && inner.matches(text, pos - width, Some(pos)) };
                                hit != negated
                            }
                            _ => unreachable!("every consuming instruction is handled above"),
                        };
                        if !holds { break; }
                        pc += 1;
                        continue;
                    }
                };
                if !step { break; }
                pc += 1;
                pos += 1;
            }
        }
        false
    }

    fn matches(&self, text: &[char], start: usize, end: Option<usize>) -> bool {
        self.run(text, start, end, &mut self.visited(text), &mut vec![None; 2 * (self.groups + 1)])
    }

    /// The leftmost match starting at or after `from`.
    pub fn find(&self, text: &[char], from: usize) -> Option<Captures> {
        let mut visited = self.visited(text);
        let mut caps = vec![None; 2 * (self.groups + 1)];
        (from..=text.len()).find(|start| self.run(text, *start, None, &mut visited, &mut caps))?;
        Some(caps.chunks_exact(2).map(|c| Some((c[0]?, c[1]?))).collect())
    }

    pub fn is_match(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        self.find(&chars, 0).is_some()
    }

    /// Every match in order, each starting where the one before ended, as text.
    pub fn find_all(&self, text: &str) -> Vec<String> {
        let mut found = Vec::new();
        self.replace_with(text, |chars, caps| {
            let (start, end) = caps[0].expect("the whole match");
            found.push(chars[start..end].iter().collect());
            String::new()
        });
        found
    }

    /// Replace every match with what `with` makes of it.
    pub fn replace_with(&self, text: &str, mut with: impl FnMut(&[char], &Captures) -> String) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let (mut copied, mut from) = (0, 0);
        while from <= chars.len() {
            let Some(caps) = self.find(&chars, from) else { break };
            let (start, end) = caps[0].expect("the whole match");
            out.extend(&chars[copied..start]);
            out.push_str(&with(&chars, &caps));
            copied = end;
            // An empty match must not be found again at the same place.
            from = if end == start { end + 1 } else { end };
        }
        out.extend(&chars[copied..]);
        out
    }

    /// Replace every match with `template`, in which `\1` to `\9` stand for the groups.
    pub fn replace_all(&self, text: &str, template: &str) -> String {
        self.replace_with(text, |chars, caps| {
            let mut out = String::new();
            let mut t = template.chars();
            while let Some(c) = t.next() {
                match (c, t.clone().next().and_then(|d| d.to_digit(10))) {
                    ('\\', Some(group)) => {
                        t.next();
                        if let Some((start, end)) = caps[group as usize] { out.extend(&chars[start..end]); }
                    }
                    _ => out.push(c),
                }
            }
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sub(pattern: &str, template: &str, text: &str) -> String { Pattern::new(pattern).replace_all(text, template) }

    #[test]
    fn literals_classes_and_groups_substitute() {
        assert_eq!(sub(r"\(\s*", "(", "a (  b ( c"), "a (b (c");
        assert_eq!(sub(r"(\d) %", r"\1%", "5 % and x %"), "5% and x %");
        assert_eq!(sub(r#""([,\.]+)"#, r#"\1""#, r#"he said "yes"., no"#), r#"he said "yes.," no"#);
        assert_eq!(sub(r"[`´‘‚’]", "'", "it’s `so´"), "it's 'so'");
        assert_eq!(sub(r"[^a-c\-]", "_", "a-bxc"), "a-b_c");
        assert_eq!(sub(r" [?!;]", "!", "a ? b"), "a! b");
    }

    #[test]
    fn repetition_is_greedy_and_alternatives_go_in_order() {
        assert_eq!(Pattern::new(r"a+|ab").find_all("aab ab"), vec!["aa", "a"]);
        assert_eq!(Pattern::new(r"\d{2,3}").find_all("1 22 4444"), vec!["22", "444"]);
        assert_eq!(Pattern::new(r"(?:ab)*c").find_all("ababc abc c"), vec!["ababc", "abc", "c"]);
        // An empty match is taken wherever one fits, also right after a match.
        assert_eq!(sub(r"x*", "-", "axxb"), "-a--b-");
    }

    #[test]
    fn anchors_boundaries_and_look_arounds_hold_their_place() {
        assert_eq!(sub(r"^ +| +$", "", "  a b  "), "a b");
        assert_eq!(Pattern::new(r"\bcat\b").find_all("cat concat cat's"), vec!["cat", "cat"]);
        assert_eq!(Pattern::new(r"\w+(?=,)").find_all("one, two three,"), vec!["one", "three"]);
        assert_eq!(Pattern::new(r"(?<![\w/.])\d+").find_all("12 a34 /5 .6 7"), vec!["12", "7"]);
        assert_eq!(Pattern::new(r"a(?!b)").find_all("ab ac a"), vec!["a", "a"]);
    }

    #[test]
    fn named_sets_follow_the_scripts() {
        assert_eq!(sub(r"([^\p{Alnum}\p{Joiner}\s])", r" \1 ", "क्या? ok!"), "क्या ?  ok ! ");
        assert_eq!(Pattern::new(r"\w+").find_all("हिंदी text_1 ૧૨"), vec!["हिंदी", "text_1", "૧૨"]);
        assert_eq!(Pattern::new(r"\d").find_all("a1૨३"), vec!["1", "૨", "३"]);
        assert!(Pattern::new(r"^\p{Lower}").is_match("été") && !Pattern::new(r"^\p{Lower}").is_match("Été"));
    }

    #[test]
    fn a_pattern_built_to_backtrack_forever_ends() {
        // Every way of cutting the run of slashes into groups fails at the end; each is tried once.
        let text = format!("a.b{} ", "/".repeat(4000));
        let t = std::time::Instant::now();
        assert!(Pattern::new(r"(?:[\w/.]+)+!").find_all(&text).is_empty());
        assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed());
    }
}
