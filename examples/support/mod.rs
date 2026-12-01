#![forbid(unsafe_code)]

pub struct Words(pub Vec<u32>);

impl Words {
    pub fn new(version: u32) -> Self {
        let mut words = Self(vec![0x0723_0203, version, 0, 65_536, 0]);
        words.op(17, &[1]); // Shader
        words.op(14, &[0, 1]); // Logical, GLSL450
        words
    }

    pub fn op(&mut self, opcode: u16, operands: &[u32]) {
        self.0
            .push(((operands.len() as u32 + 1) << 16) | u32::from(opcode));
        self.0.extend(operands);
    }

    pub fn entry(&mut self, model: u32, function: u32, name: &str, interface: &[u32]) {
        let name = name.bytes().chain([0]).collect::<Vec<_>>();
        let mut operands = vec![model, function];
        for chunk in name.chunks(4) {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            operands.push(u32::from_le_bytes(word));
        }
        operands.extend(interface);
        self.op(15, &operands);
    }

    pub fn bind(&mut self, id: u32, set: u32, binding: u32) {
        self.op(71, &[id, 34, set]);
        self.op(71, &[id, 33, binding]);
    }

    pub fn offset(&mut self, ty: u32, member: u32, offset: u32) {
        self.op(72, &[ty, member, 35, offset]);
    }
}

// A compute shader loading the second member of an explicitly laid out uniform block.
pub fn shifted_uniform(offset: u32, binding: u32, base: u32) -> Vec<u32> {
    let id = |index| base + index;
    let mut module = Words::new(0x0001_0000);
    module.entry(5, id(12), "main", &[]);
    module.op(16, &[id(12), 17, 1, 1, 1]); // LocalSize
    module.op(71, &[id(4), 2]); // Block
    module.offset(id(4), 0, 0);
    module.offset(id(4), 1, offset);
    module.offset(id(4), 2, 32);
    module.bind(id(7), 0, binding);
    module.op(19, &[id(1)]);
    module.op(22, &[id(2), 32]);
    module.op(23, &[id(3), id(2), 4]);
    module.op(30, &[id(4), id(3), id(2), id(3)]);
    module.op(32, &[id(5), 2, id(4)]);
    module.op(32, &[id(6), 2, id(2)]);
    module.op(59, &[id(5), id(7), 2]);
    module.op(21, &[id(8), 32, 0]);
    module.op(43, &[id(8), id(9), 1]);
    module.op(33, &[id(10), id(1)]);
    module.op(54, &[id(1), id(12), 0, id(10)]);
    module.op(248, &[id(13)]);
    module.op(65, &[id(6), id(14), id(7), id(9)]);
    module.op(61, &[id(2), id(15), id(14)]);
    module.op(253, &[]);
    module.op(56, &[]);
    module.0
}
