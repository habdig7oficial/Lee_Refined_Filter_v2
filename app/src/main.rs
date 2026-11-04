use hdf5_pure::{File, DType, Datatype, CompoundType, FormatError};
use std::error::Error;

const H5_FILE : &str = "inputs/swiss_alps.h5";
const DATASET : &str = "/science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram";

#[derive(Debug, Clone, Copy)]
struct Pixel {
    r: f32,
    i: f32   
}


fn main() -> Result<(), Box<dyn Error>> {
    let file = File::open(H5_FILE).unwrap();
    let dataset = file.dataset(DATASET).unwrap();

    match dataset.dtype()? {
        DType::Compound(fields) => {
            for (name, dtype) in fields {
                println!("Field name: {}, Type: {:?}", name, dtype);
            }
        }
        other => {
            println!("This dataset is not a compound type. Found: {:?}", other);
        }
    }

    println!("{:?}", dataset.shape());

    let pixels: Vec<Pixel> = dataset.read_raw()?
        .chunks_exact(8)
        .map(|chunk| {
            let r = f32::from_ne_bytes(chunk[0..4].try_into().unwrap());
            let i = f32::from_ne_bytes(chunk[4..8].try_into().unwrap());
            Pixel { r, i }
        })
        .collect();

    for p in pixels {
        println!("r: {}, i: {}", p.r, p.i);
    }

    Ok(())
}
