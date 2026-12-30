pub fn prompt(id: usize, size: usize) -> Vec<u32> {
    let mut seed = 0x9e37_79b9 ^ id as u32;
    (0..size)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            1 + seed % 30_000
        })
        .collect()
}
