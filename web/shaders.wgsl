// Parámetros generales enviados desde CPU (Uniform Buffer)
struct Params {
    m: u32,           // Número de filas (instancias N)
    d: u32,           // Número de columnas (características D + sesgo)
    alpha: f32,       // Tasa de aprendizaje (learning rate)
    _pad: u32,        // Relleno de alineación a 16 bytes exigido por WebGPU
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> errors: array<f32>;

// SHADER 1: Paso hacia adelante (Forward) -> e_i = (X_i * theta) - y_i
// Cada hilo procesa una fila completa (i) en paralelo
@compute @workgroup_size(256)
fn compute_errors(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.x;
    if (row >= params.m) {
        return;
    }

    var pred: f32 = 0.0;
    let offset = row * params.d;
    for (var j: u32 = 0u; j < params.d; j = j + 1u) {
        pred = pred + X[offset + j] * theta[j];
    }
    errors[row] = pred - y[row];
}

// SHADER 2: Gradiente y actualización -> theta_j = theta_j - (alpha / m) * sum(X_ij * e_i)
// Un workgroup de 256 hilos colabora usando memoria compartida para cada atributo j
var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn update_weights(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let col = wg_id.x; // Cada workgroup se encarga de una característica j
    if (col >= params.d) {
        return;
    }

    let tid = local_id.x;
    var partial: f32 = 0.0;

    // Cada hilo suma un subconjunto de filas con salto de 256 (grid-stride loop)
    var i: u32 = tid;
    while (i < params.m) {
        partial = partial + X[i * params.d + col] * errors[i];
        i = i + 256u;
    }
    shared_sum[tid] = partial;
    workgroupBarrier(); // Sincroniza los 256 hilos antes de reducir

    // Reducción paralela en árbol dentro de workgroup memory
    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    // El hilo 0 actualiza el peso final en memoria global
    if (tid == 0u) {
        let grad = shared_sum[0] / f32(params.m);
        theta[col] = theta[col] - params.alpha * grad;
    }
}