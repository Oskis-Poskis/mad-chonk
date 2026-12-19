//! Thompson construction of the tekken-num3 pattern (llama.cpp's compiler, same instruction layout).

use super::tekken::{CAT_LL, CAT_LO, CAT_LU, CAT_M, CAT_N, CAT_SPACE, CSet, Inst, Look};

#[derive(Clone)]
enum Node {
    Set(usize),
    Cat(Vec<usize>),
    Alt(Vec<usize>),
    /// max < 0: no limit
    Rep {
        min: u32,
        max: i32,
        kid: usize,
    },
    Look {
        negated: bool,
        kid: usize,
    },
}

struct Builder {
    nodes: Vec<Node>,
    pub(super) sets: Vec<CSet>,
    pub(super) code: Vec<Inst>,
    pub(super) looks: Vec<Look>,
    pending: Vec<(usize, usize)>,
}

impl Builder {
    fn new() -> Builder {
        Builder {
            nodes: vec![],
            sets: vec![],
            code: vec![],
            looks: vec![],
            pending: vec![],
        }
    }

    fn add(&mut self, n: Node) -> usize {
        self.nodes.push(n);
        self.nodes.len() - 1
    }

    fn set(&mut self, s: CSet) -> usize {
        self.nodes.push(Node::Set(self.sets.len()));
        self.sets.push(s);
        self.nodes.len() - 1
    }

    fn emit(&mut self, op: Inst) -> usize {
        self.code.push(op);
        self.code.len() - 1
    }

    fn here(&self) -> usize {
        self.code.len()
    }

    /// Thompson construction, same instruction layout as llama.cpp's compiler.
    fn gen_node(&mut self, n: usize) {
        let node = self.nodes[n].clone();
        match node {
            Node::Set(s) => {
                let c = self.sets[s].clone();
                self.sets.push(c);
                self.emit(Inst::Set(self.sets.len() - 1));
            }
            Node::Cat(kids) => {
                for k in kids {
                    self.gen_node(k);
                }
            }
            Node::Alt(kids) => {
                let mut jumps = vec![];
                for (i, &k) in kids.iter().enumerate() {
                    if i + 1 < kids.len() {
                        let split = self.emit(Inst::Split(0, 0));
                        self.gen_node(k);
                        jumps.push(self.emit(Inst::Jmp(0)));
                        self.code[split] = Inst::Split(split + 1, self.here());
                    } else {
                        self.gen_node(k);
                    }
                }
                let h = self.here();
                for j in jumps {
                    self.code[j] = Inst::Jmp(h);
                }
            }
            Node::Rep { min, max, kid } => {
                for _ in 0..min {
                    self.gen_node(kid);
                }
                if max < 0 {
                    let split = self.emit(Inst::Split(0, 0));
                    self.gen_node(kid);
                    self.emit(Inst::Jmp(split));
                    self.code[split] = Inst::Split(split + 1, self.here());
                } else {
                    let mut splits = vec![];
                    for _ in 0..(max as u32 - min) {
                        splits.push(self.emit(Inst::Split(0, 0)));
                        self.gen_node(kid);
                    }
                    let h = self.here();
                    for s in splits {
                        self.code[s] = Inst::Split(s + 1, h);
                    }
                }
            }
            Node::Look { negated, kid } => {
                let li = self.looks.len();
                self.looks.push(Look {
                    pc: 0,
                    end: 0,
                    single: None,
                    negated,
                });
                self.pending.push((li, kid));
                self.emit(Inst::Look(li));
            }
        }
    }

    fn compile(mut self, root: usize) -> Program {
        self.gen_node(root);
        self.emit(Inst::Match);
        // lookahead bodies are placed after the main program; a body may add more lookups (C++
        // re-evaluates pending.size() each iteration)
        let mut i = 0;
        while i < self.pending.len() {
            let (li, kid) = self.pending[i];
            i += 1;
            self.looks[li].pc = self.here();
            if let Node::Set(s) = self.nodes[kid].clone() {
                self.looks[li].single = Some(s);
            }
            self.gen_node(kid);
            self.emit(Inst::Match);
            self.looks[li].end = self.here();
        }
        Program {
            sets: self.sets,
            code: self.code,
            looks: self.looks,
        }
    }
}

pub(super) struct Program {
    pub(super) sets: Vec<CSet>,
    pub(super) code: Vec<Inst>,
    pub(super) looks: Vec<Look>,
}

pub(super) fn tekken_num3_program() -> Program {
    let mut b = Builder::new();
    let crlf = CSet::ranges(&[(10, 10), (13, 13)]);
    let crlf_slash = CSet::ranges(&[(10, 10), (13, 13), (47, 47)]);
    let space = CSet::cats(CAT_SPACE);
    let l = CSet::cats(CAT_LU | CAT_LL | CAT_LO);
    let n = CSet::cats(CAT_N);
    let m = CSet::cats(CAT_M);
    let not_space = CSet {
        ranges: vec![],
        cats: CAT_SPACE,
        ex_ranges: vec![],
        negated: true,
    };
    // none_of({crlf, L, N}) = ~union, none_of({space, L, N}) = ~union
    let ln = l.union(&n);
    let prefix_set = CSet {
        negated: true,
        ..crlf.union(&ln)
    };
    let punct_set = CSet {
        negated: true,
        ..space.union(&ln)
    };
    // upper_ascii = (L|M) - [a-z], lower_ascii = (L|M) - [A-Z]
    let lm = l.union(&m);
    let upper = CSet {
        ex_ranges: vec![(97, 122)],
        ..lm.clone()
    };
    let lower = CSet {
        ex_ranges: vec![(65, 90)],
        ..lm
    };
    let sp = CSet::ranges(&[(32, 32)]);

    let s_prefix = b.set(prefix_set);
    let s_punct = b.set(punct_set);
    let s_upper = b.set(upper);
    let s_lower = b.set(lower);
    let s_space = b.set(space);
    let s_crlf = b.set(crlf);
    let s_crlf_slash = b.set(crlf_slash);
    let s_not_space = b.set(not_space);
    let s_n = b.set(n);
    let s_sp = b.set(sp);

    // tekken_words = (prefix + star(upper) + plus(lower)) | (prefix + plus(upper) + star(lower))
    let opt_prefix = b.add(Node::Rep {
        min: 0,
        max: 1,
        kid: s_prefix,
    });
    let star_upper = b.add(Node::Rep {
        min: 0,
        max: -1,
        kid: s_upper,
    });
    let plus_lower = b.add(Node::Rep {
        min: 1,
        max: -1,
        kid: s_lower,
    });
    let plus_upper = b.add(Node::Rep {
        min: 1,
        max: -1,
        kid: s_upper,
    });
    let star_lower = b.add(Node::Rep {
        min: 0,
        max: -1,
        kid: s_lower,
    });
    let t1 = b.add(Node::Cat(vec![opt_prefix, star_upper, plus_lower]));
    let t2 = b.add(Node::Cat(vec![opt_prefix, plus_upper, star_lower]));
    let tekken = b.add(Node::Alt(vec![t1, t2]));

    // num3_right = rep(N, 1, 3) + ahead(star(rep(N, 3, 3)) + not_ahead(N))
    let rep33 = b.add(Node::Rep {
        min: 3,
        max: 3,
        kid: s_n,
    });
    let star33 = b.add(Node::Rep {
        min: 0,
        max: -1,
        kid: rep33,
    });
    let not_n = b.add(Node::Look {
        negated: true,
        kid: s_n,
    });
    let ahead_body = b.add(Node::Cat(vec![star33, not_n]));
    let ahead = b.add(Node::Look {
        negated: false,
        kid: ahead_body,
    });
    let rep13 = b.add(Node::Rep {
        min: 1,
        max: 3,
        kid: s_n,
    });
    let num3 = b.add(Node::Cat(vec![rep13, ahead]));
    let rep12 = b.add(Node::Rep {
        min: 1,
        max: 2,
        kid: s_n,
    });

    // (opt(' ') + plus(none_of({space, L, N}))) + star(crlf_slash)
    let opt_sp = b.add(Node::Rep {
        min: 0,
        max: 1,
        kid: s_sp,
    });
    let plus_punct = b.add(Node::Rep {
        min: 1,
        max: -1,
        kid: s_punct,
    });
    let punct = b.add(Node::Cat(vec![opt_sp, plus_punct]));
    let star_slash = b.add(Node::Rep {
        min: 0,
        max: -1,
        kid: s_crlf_slash,
    });
    let punct_run = b.add(Node::Cat(vec![punct, star_slash]));

    // spaces = (star(space) + plus(crlf)) | (plus(space) + not_ahead(not_space)) | plus(space)
    let star_space = b.add(Node::Rep {
        min: 0,
        max: -1,
        kid: s_space,
    });
    let plus_crlf = b.add(Node::Rep {
        min: 1,
        max: -1,
        kid: s_crlf,
    });
    let spaces1 = b.add(Node::Cat(vec![star_space, plus_crlf]));
    let plus_space = b.add(Node::Rep {
        min: 1,
        max: -1,
        kid: s_space,
    });
    let look_ns = b.add(Node::Look {
        negated: true,
        kid: s_not_space,
    });
    let spaces2 = b.add(Node::Cat(vec![plus_space, look_ns]));
    let spaces = b.add(Node::Alt(vec![spaces1, spaces2, plus_space]));

    let root = b.add(Node::Alt(vec![tekken, num3, rep12, punct_run, spaces]));
    b.compile(root)
}
