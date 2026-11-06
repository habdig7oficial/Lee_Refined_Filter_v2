use hdf5_pure::{File, DType};
use opencv::{prelude::*, core::{Mat}, highgui};

use std::error::Error;

const H5_FILE : &str = "inputs/swiss_alps.h5";
//const DATASET : &str = "/science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram";
const DATASET : &str = "/science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/coherenceMagnitude";

//const H5_FILE : &str = "inputs/phi_raster_noisy.h5";
//const DATASET : &str = "/data";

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

    let (width, height): (i32, i32) = (dataset.shape()?[0] as i32, dataset.shape()?[1] as i32);
    println!("W: {}, H: {}", width, height);

    let bytes : Vec<f32> = dataset.read_f32()?;



    let min_val = bytes.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_val = bytes.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    let normalized_data: Vec<f32> = bytes
        .iter()
        .map(|&val| (val - min_val) / (max_val - min_val))
        .collect();

    let mat = Mat::from_slice(&normalized_data)?;
    let img = mat.reshape(1, height)?;

    let _ = highgui::imshow("Hello", &img);        
    let _ = highgui::wait_key(0);

    Ok(())
}
