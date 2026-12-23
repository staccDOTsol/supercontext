// Stream length-prefixed frames so Python can apply the same SGR rule to both outputs.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let name = std::env::args().nth(1).expect("expected effect name");
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    let effect = ttfx::effects::registry()
        .into_iter()
        .find(|e| e.name() == name)
        .expect("unregistered effect");
    let mut out = io::BufWriter::new(io::stdout().lock());
    for frame in effect.frames(&text) {
        out.write_all(&(frame.len() as u64).to_le_bytes())?;
        out.write_all(frame.as_bytes())?;
    }
    out.flush()
}
