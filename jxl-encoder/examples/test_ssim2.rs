//! Test SSIMULACRA2 calculation directly
mod ssim2_compat;

fn main() {
    let width = 300;
    let height = 300;

    // Create original horizontal gradient
    let original: Vec<[f32; 3]> = (0..(width * height))
        .map(|i| {
            let x = i % width;
            let val = x as f32 * 255.0 / width as f32 / 255.0;
            [val, val, val]
        })
        .collect();

    // Create decoded (simulated ~5% error)
    let decoded: Vec<[f32; 3]> = (0..(width * height))
        .map(|i| {
            let x = i % width;
            let base_val = x as f32 * 255.0 / width as f32 / 255.0;
            // Add some error similar to what we saw
            let error = (x as f32 / 300.0 - 0.5) * 0.1;
            let val = (base_val + error).clamp(0.0, 1.0);
            [val, val, val]
        })
        .collect();

    println!("Original[0]: {:?}", original[0]);
    println!("Original[100]: {:?}", original[100]);
    println!("Original[299]: {:?}", original[299]);
    println!("Decoded[0]: {:?}", decoded[0]);
    println!("Decoded[100]: {:?}", decoded[100]);
    println!("Decoded[299]: {:?}", decoded[299]);

    let ssim2 =
        ssim2_compat::compute_encoded_rgbf32_ssimulacra2(&original, &decoded, width, height)
            .expect("SSIM2 failed");
    println!("SSIM2: {:.2}", ssim2);
}
