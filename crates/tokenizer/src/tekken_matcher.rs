//! PikeVM matcher for the tekken-num3 program (llama.cpp's matcher, same thread semantics).

use super::tekken::Inst;
use super::tekken_build::Program;

#[derive(Clone, Copy, Debug)]
struct Thread {
    pc: usize,
    start: usize,
}

pub(super) struct Matcher<'a> {
    prog: &'a Program,
    cpts: &'a [u32],
    cats: &'a [u32],
    e: usize,
    mark: Vec<u32>,
    generation: u32,
    memo: Vec<i8>,
    stack: Vec<usize>,
}

impl<'a> Matcher<'a> {
    pub(super) fn new(prog: &'a Program, cpts: &'a [u32], cats: &'a [u32]) -> Matcher<'a> {
        let e = cpts.len();
        Matcher {
            prog,
            cpts,
            cats,
            e,
            mark: vec![0; prog.code.len()],
            generation: 0,
            memo: vec![-1; prog.looks.len() * (e + 1)],
            stack: vec![],
        }
    }

    fn next_gen(&mut self) {
        self.generation += 1;
        if self.generation == 0 {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.generation = 1;
        }
    }

    /// Follow zero-width instructions from `pc0`, adding threads in priority order.
    fn add_thread(&mut self, list: &mut Vec<Thread>, pc0: usize, start: usize, i: usize) {
        self.stack.clear();
        self.stack.push(pc0);
        while let Some(pc) = self.stack.pop() {
            if self.mark[pc] == self.generation {
                continue;
            }
            self.mark[pc] = self.generation;
            match self.prog.code[pc] {
                Inst::Jmp(x) => self.stack.push(x),
                Inst::Split(x, y) => {
                    self.stack.push(y);
                    self.stack.push(x);
                }
                Inst::Look(li) => {
                    if self.check_look(li, i) {
                        self.stack.push(pc + 1);
                    }
                }
                Inst::Set(_) | Inst::Match => list.push(Thread { pc, start }),
            }
        }
    }

    fn check_look(&mut self, li: usize, i: usize) -> bool {
        let idx = li * (self.e + 1) + i;
        let m = self.memo[idx];
        if m >= 0 {
            return m != 0;
        }
        let look = self.prog.looks[li];
        if let Some(s) = look.single {
            let found = i < self.e && self.prog.sets[s].matches(self.cpts[i], self.cats[i]);
            let res = found != look.negated;
            self.memo[idx] = res as i8;
            res
        } else {
            self.sweep_look(li);
            self.memo[idx] != 0
        }
    }

    /// Lookahead result at all positions of the chunk, from right to left (llama.cpp's `sweep_look`).
    fn sweep_look(&mut self, li: usize) {
        let look = self.prog.looks[li];
        let n = look.end - look.pc;
        let mut ok = vec![0u8; n];
        let mut ok_next = vec![0u8; n];
        let mut j = self.e + 1;
        while j > 0 {
            j -= 1;
            ok.iter_mut().for_each(|v| *v = 0);
            let mut changed = true;
            while changed {
                changed = false;
                for k in (0..n).rev() {
                    if ok[k] != 0 {
                        continue;
                    }
                    let v = match self.prog.code[look.pc + k] {
                        Inst::Match => true,
                        Inst::Set(x) => {
                            j < self.e
                                && ok_next.get(k + 1).copied().unwrap_or(0) != 0
                                && self.prog.sets[x].matches(self.cpts[j], self.cats[j])
                        }
                        Inst::Jmp(x) => ok[x - look.pc] != 0,
                        Inst::Split(x, y) => ok[x - look.pc] != 0 || ok[y - look.pc] != 0,
                        Inst::Look(l2) => {
                            ok.get(k + 1).copied().unwrap_or(0) != 0 && self.check_look(l2, j)
                        }
                    };
                    if v {
                        ok[k] = 1;
                        changed = true;
                    }
                }
            }
            let res = (ok[0] != 0) != look.negated;
            self.memo[li * (self.e + 1) + j] = res as i8;
            std::mem::swap(&mut ok, &mut ok_next);
        }
    }

    /// Leftmost-first match starting at or after `from`; an empty match at `no_empty_at` is not allowed.
    pub(super) fn search(&mut self, from: usize, no_empty_at: usize) -> Option<(usize, usize)> {
        let mut matched = false;
        let (mut ms, mut me) = (from, from);
        let mut i = from;
        let mut clist: Vec<Thread> = vec![];
        let mut nlist: Vec<Thread> = vec![];
        self.next_gen();
        loop {
            if !matched {
                self.add_thread(&mut clist, 0, i, i);
            }
            if clist.is_empty() && (matched || i >= self.e) {
                break;
            }
            nlist.clear();
            self.next_gen();
            for &t in &clist {
                let inst = self.prog.code[t.pc];
                if let Inst::Match = inst {
                    if t.start == no_empty_at && i == no_empty_at {
                        continue;
                    }
                    matched = true;
                    ms = t.start;
                    me = i;
                    break;
                }
                if let Inst::Set(x) = inst
                    && i < self.e
                    && self.prog.sets[x].matches(self.cpts[i], self.cats[i])
                {
                    self.add_thread(&mut nlist, t.pc + 1, t.start, i + 1);
                }
            }
            std::mem::swap(&mut clist, &mut nlist);
            if i >= self.e {
                break;
            }
            i += 1;
        }
        matched.then_some((ms, me))
    }
}
