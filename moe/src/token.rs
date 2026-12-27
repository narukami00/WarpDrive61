use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};
pub struct Tokenizer {
    byte: [u32; 256],
    text: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
}
impl Tokenizer {
    pub fn new(tokens: Vec<String>, merges: Vec<String>) -> Self {
        assert_eq!(tokens.len(), 248320);
        assert_eq!(tokens[248045], "<|im_start|>");
        assert_eq!(tokens[248046], "<|im_end|>");
        assert_eq!(tokens[248068], "<think>");
        let ids: HashMap<_, _> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if let (Some(&x), Some(&y), Some(&z)) =
                    (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
                {
                    ranks.insert((x, y), (i as u32, z));
                }
            }
        }

        let mut n = 256;
        let mut inv = HashMap::new();
        let byte = std::array::from_fn(|i| {
            let code = if matches!(i,33..=126|161..=172|174..=255) {
                i
            } else {
                n += 1;
                n - 1
            };
            let ch = char::from_u32(code as u32).unwrap();
            inv.insert(ch, i as u8);
            ids[&ch.to_string()]
        });
        let text = tokens
            .iter()
            .map(|s| {
                s.chars()
                    .map(|ch| inv.get(&ch).copied().unwrap_or(b'?'))
                    .collect()
            })
            .collect();
        Self { byte, text, ranks }
    }
    #[cfg(test)]
    pub fn byte_test() -> Self {
        let byte = std::array::from_fn(|i| i as u32);
        let text = (0u8..=255).map(|b| vec![b]).collect();
        Self {
            byte,
            text,
            ranks: HashMap::new(),
        }
    }
    pub fn bytes(&self, id: u32) -> &[u8] {
        &self.text[id as usize]
    }
    fn bpe(&self, s: &str) -> Vec<u32> {
        let mut v: Vec<u32> = s.bytes().map(|b| self.byte[b as usize]).collect();
        let n = v.len();
        if n == 0 {
            return v;
        }
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::new();
        let add = |h: &mut BinaryHeap<_>, i: usize, j: usize, v: &[u32]| {
            if i < n && j < n {
                if let Some(&(r, k)) = self.ranks.get(&(v[i], v[j])) {
                    h.push(Reverse((r, i, j, k, v[i], v[j])));
                }
            }
        };
        for (i, &j) in next.iter().enumerate() {
            add(&mut heap, i, j, &v)
        }
        while let Some(Reverse((_, i, j, k, a, b))) = heap.pop() {
            if v[i] != a || v[j] != b || next[i] != j {
                continue;
            }
            v[i] = k;
            v[j] = u32::MAX;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i
            }
            add(&mut heap, prev[i], i, &v);
            add(&mut heap, i, next[i], &v);
        }
        v.retain(|&i| i != u32::MAX);
        v
    }

    // GPT byte-level BPE with Qwen's single-digit and whitespace boundaries.
    pub fn encode(&self, s: &str) -> Vec<u32> {
        let c: Vec<char> = s.chars().collect();
        let mut ids = vec![];
        let mut i = 0;
        let punct = |x: char| !x.is_whitespace() && !x.is_alphabetic() && !x.is_numeric();
        while i < c.len() {
            let a = i;
            if c[i] == '\''
                && i + 1 < c.len()
                && matches!(c[i + 1].to_ascii_lowercase(), 's' | 't' | 'm' | 'd')
            {
                i += 2;
            } else if c[i] == '\''
                && i + 2 < c.len()
                && matches!(
                    (c[i + 1].to_ascii_lowercase(), c[i + 2].to_ascii_lowercase()),
                    ('r', 'e') | ('v', 'e') | ('l', 'l')
                )
            {
                i += 3;
            } else if c[i].is_alphabetic()
                || (!matches!(c[i], '\r' | '\n')
                    && !c[i].is_numeric()
                    && c.get(i + 1).is_some_and(|x| x.is_alphabetic()))
            {
                i += 1;
                while i < c.len() && c[i].is_alphabetic() {
                    i += 1;
                }
            } else if c[i].is_numeric() {
                i += 1;
            } else if punct(c[i]) || (c[i] == ' ' && c.get(i + 1).is_some_and(|x| punct(*x))) {
                i += 1;
                while i < c.len() && punct(c[i]) {
                    i += 1;
                }
                while i < c.len() && matches!(c[i], '\r' | '\n') {
                    i += 1;
                }
            } else {
                let mut newline = None;
                while i < c.len() && c[i].is_whitespace() {
                    if matches!(c[i], '\r' | '\n') {
                        newline = Some(i + 1);
                    }
                    i += 1;
                }
                if let Some(j) = newline {
                    i = j;
                } else if i < c.len() && i > a + 1 {
                    i -= 1;
                }
            }
            ids.extend(self.bpe(&c[a..i].iter().collect::<String>()));
        }
        ids
    }
    pub fn turn(&self, s: &str, first: bool) -> Vec<u32> {
        let mut v = vec![];
        if !first {
            v.push(248046);
            v.extend(self.encode("\n"));
        }
        v.push(248045);
        v.extend(self.encode("user\n"));
        v.extend(self.encode(s.trim()));
        v.push(248046);
        v.extend(self.encode("\n"));
        v.push(248045);
        v.extend(self.encode("assistant\n"));
        v.push(248068);
        v.extend(self.encode("\n\n"));
        v.push(248069);
        v.extend(self.encode("\n\n"));
        v
    }
}
