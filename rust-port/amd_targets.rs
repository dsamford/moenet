//! AMD HSA machine IDs from LLVM's AMDGPU ABI. Keep the compiler and HIP
//! loader on the same allowlist. A family or wave-size match is insufficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Dot64,
    Dot32,
    Mfma16,
    Mfma32,
    Wmma3,
    Wmma4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub name: &'static str,
    pub machine: u8,
    pub isa: Isa,
}

impl Target {
    pub const fn wave(self) -> u8 {
        match self.isa {
            Isa::Dot32 | Isa::Wmma3 | Isa::Wmma4 => 32,
            Isa::Dot64 | Isa::Mfma16 | Isa::Mfma32 => 64,
        }
    }

    pub const fn has_matrix(self) -> bool {
        !matches!(self.isa, Isa::Dot32 | Isa::Dot64)
    }
}

macro_rules! targets {
    ($($id:literal : $name:literal => $isa:ident),+ $(,)?) => {
        pub const TARGETS: &[Target] = &[$(Target {
            name: $name, machine: $id, isa: Isa::$isa,
        }),+];
    };
}

targets! {
    0x2f: "gfx906" => Dot64,
    0x30: "gfx908" => Mfma16,
    0x3f: "gfx90a" => Mfma16,
    0x4c: "gfx942" => Mfma32,
    0x4f: "gfx950" => Mfma32,
    0x34: "gfx1011" => Dot32,
    0x35: "gfx1012" => Dot32,
    0x36: "gfx1030" => Dot32,
    0x37: "gfx1031" => Dot32,
    0x38: "gfx1032" => Dot32,
    0x3e: "gfx1034" => Dot32,
    0x41: "gfx1100" => Wmma3,
    0x46: "gfx1101" => Wmma3,
    0x47: "gfx1102" => Wmma3,
    0x44: "gfx1103" => Wmma3,
    0x43: "gfx1150" => Wmma3,
    0x4a: "gfx1151" => Wmma3,
    0x55: "gfx1152" => Wmma3,
    0x58: "gfx1153" => Wmma3,
    0x48: "gfx1200" => Wmma4,
    0x4e: "gfx1201" => Wmma4,
}
