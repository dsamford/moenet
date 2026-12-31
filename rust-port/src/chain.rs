//! In-process reference for contiguous worker stages. Uses the Flash frame
//! cursor convention after transport validation. No sockets or serialization.
use crate::{
    pipeline::{advance, Cursor, Window},
    Result, Segment,
};

pub struct Chain {
    stages: Vec<Segment>,
    cursor: Cursor,
    window: Window,
    failed: bool,
}

impl Chain {
    /// Workers must be unstarted and have the same numerical and state geometry.
    /// Each worker can independently select its local execution options and pools.
    pub fn new(stages: Vec<Segment>) -> Result<Self> {
        let d = stages.first().ok_or("empty worker chain")?.config();
        if stages
            .iter()
            .any(|s| s.config() != d || s.failed() || s.high_water() != 0)
            || stages
                .windows(2)
                .any(|p| p[0].last_block().checked_add(1) != Some(p[1].first_block()))
        {
            return Err("expected compatible consecutive, idle stages".into());
        }
        crate::execution::check_sessions(stages.iter().flat_map(Segment::pools))?;
        let window = Window::seek(0, d.capacity as u32, d.max_rollback as u32);
        Ok(Self {
            stages,
            cursor: Cursor {
                seq: 0,
                last: 0,
                end: 0,
            },
            window,
            failed: false,
        })
    }
    pub fn stages(&self) -> &[Segment] {
        &self.stages
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    /// Last successfully completed physical sequence, evaluated end and high water.
    pub fn progress(&self) -> (u32, u32, u32) {
        (self.cursor.seq, self.window.end, self.window.top)
    }
    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
        self.cursor = Cursor {
            seq: 0,
            last: 0,
            end: 0,
        };
        self.window = Window::seek(0, self.window.capacity, self.window.depth);
        self.failed = false;
    }
    /// First frame has seq 1 and position 0. A shorter accepted prefix can be
    /// followed by a frame starting inside the previous batch. Rejected headers
    /// change nothing. A worker failure requires resetting the entire chain.
    pub fn submit(
        &mut self,
        seq: u32,
        pos: u32,
        wide: bool,
        mut rows: Vec<f32>,
    ) -> Result<Vec<f32>> {
        let d = self.stages[0].config();
        let stride = d.width * d.streams;
        if self.failed
            || !rows.len().is_multiple_of(stride)
            || rows.len() / stride > d.max_rows
            || rows.iter().any(|v| !v.is_finite())
        {
            return Err("failed chain or malformed residuals".into());
        }
        let mut cursor = Cursor {
            seq: self.cursor.seq,
            last: self.cursor.last,
            end: self.cursor.end,
        };
        let w = &self.window;
        let mut window = Window {
            base: w.base,
            end: w.end,
            top: w.top,
            capacity: w.capacity,
            depth: w.depth,
        };
        if !advance(
            &mut cursor,
            &mut window,
            seq,
            pos,
            (rows.len() / stride) as u32,
            wide,
            d.max_rows as u32,
        ) {
            return Err("invalid frame sequence, length, position or rollback".into());
        }
        self.failed = true;
        for s in &mut self.stages {
            s.rollback(pos as usize)?;
            rows = s.decode_owned(pos as usize, rows)?;
            if (s.end(), s.high_water()) != (window.end as usize, window.top as usize) {
                return Err("inconsistent stage progress".into());
            }
        }
        self.cursor = cursor;
        self.window = window;
        self.failed = false;
        Ok(rows)
    }
}
