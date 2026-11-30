function generateDataset(N, D) {
    const cols = D + 1;
    const X = new Float32Array(N * cols);
    const y = new Float32Array(N);
    const trueTheta = new Float32Array(cols);

    for (let j = 0; j < cols; j++) {
        trueTheta[j] = ((j % 5) - 2) * 0.5 + 0.25;
    }

    let seed = 42;
    const rand = () => {
        seed = (seed * 1664525 + 1013904223) % 4294967296;
        return (seed / 4294967296) * 2 - 1;
    };

    for (let i = 0; i < N; i++) {
        let target = 0;
        X[i * cols] = 1.0;
        target += trueTheta[0];
        for (let j = 1; j < cols; j++) {
            const val = rand();
            X[i * cols + j] = val;
            target += val * trueTheta[j];
        }
        y[i] = target + rand() * 0.05;
    }
    return { X, y, N, D, cols };
}

async function loadRealDataset(key) {
    const meta = await fetch("./data/metadata.json").then(r => r.json());
    const info = meta[key];
    const [bufX, bufY] = await Promise.all([
        fetch(`./data/${key}_X.bin`).then(r => r.arrayBuffer()),
        fetch(`./data/${key}_y.bin`).then(r => r.arrayBuffer())
    ]);
    return {
        name: info.name,
        X: new Float32Array(bufX),
        y: new Float32Array(bufY),
        N: info.N,
        D: info.D,
        cols: info.D + 1
    };
}

function evaluateMetrics(X, y, theta, N, cols) {
    let ssRes = 0.0;
    let meanY = 0.0;
    for (let i = 0; i < N; i++) meanY += y[i];
    meanY /= N;

    let ssTot = 0.0;
    for (let i = 0; i < N; i++) {
        let pred = 0.0;
        const offset = i * cols;
        for (let j = 0; j < cols; j++) {
            pred += X[offset + j] * theta[j];
        }
        const err = y[i] - pred;
        ssRes += err * err;
        const diffMean = y[i] - meanY;
        ssTot += diffMean * diffMean;
    }
    return { mse: ssRes / N, r2: 1.0 - (ssRes / ssTot) };
}

async function runWebGPU(X, y, N, cols, epochs, alpha) {
    if (!navigator.gpu) throw new Error("WebGPU no está soportado.");

    const tInitStart = performance.now();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No se pudo obtener adaptador GPU. Reinicia Chrome.");
    const device = await adapter.requestDevice();
    const shaderCode = await fetch("./shaders.wgsl").then(r => r.text());
    const shaderModule = device.createShaderModule({ code: shaderCode });

    const bindGroupLayout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }
        ]
    });

    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const pipelineErrors = device.createComputePipeline({
        layout: pipelineLayout, compute: { module: shaderModule, entryPoint: "compute_errors" }
    });
    const pipelineUpdate = device.createComputePipeline({
        layout: pipelineLayout, compute: { module: shaderModule, entryPoint: "update_weights" }
    });
    const initTimeMs = performance.now() - tInitStart;

    const tTransferStart = performance.now();
    const paramsData = new ArrayBuffer(16);
    const paramsView = new DataView(paramsData);
    paramsView.setUint32(0, N, true);
    paramsView.setUint32(4, cols, true);
    paramsView.setFloat32(8, alpha, true);
    paramsView.setUint32(12, 0, true);

    const paramBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(paramBuffer, 0, paramsData);

    const xBuffer = device.createBuffer({ size: X.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(xBuffer, 0, X);

    const yBuffer = device.createBuffer({ size: y.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(yBuffer, 0, y);

    const thetaInit = new Float32Array(cols);
    const thetaBuffer = device.createBuffer({
        size: thetaInit.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });
    device.queue.writeBuffer(thetaBuffer, 0, thetaInit);

    const errorBuffer = device.createBuffer({ size: y.byteLength, usage: GPUBufferUsage.STORAGE });
    const readbackBuffer = device.createBuffer({ size: thetaInit.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    await device.queue.onSubmittedWorkDone();
    const transferTimeMs = performance.now() - tTransferStart;

    const sharedBindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: paramBuffer } },
            { binding: 1, resource: { buffer: xBuffer } },
            { binding: 2, resource: { buffer: yBuffer } },
            { binding: 3, resource: { buffer: thetaBuffer } },
            { binding: 4, resource: { buffer: errorBuffer } }
        ]
    });

    // Bucle de entrenamiento en GPU (envío por época para evitar timeout TDR en GPU integrada)
    const workgroupsRows = Math.ceil(N / 256);
    const tTrainStart = performance.now();

    for (let e = 0; e < epochs; e++) {
        const encoder = device.createCommandEncoder();

        const pass1 = encoder.beginComputePass();
        pass1.setPipeline(pipelineErrors);
        pass1.setBindGroup(0, sharedBindGroup);
        pass1.dispatchWorkgroups(workgroupsRows);
        pass1.end();

        const pass2 = encoder.beginComputePass();
        pass2.setPipeline(pipelineUpdate);
        pass2.setBindGroup(0, sharedBindGroup);
        pass2.dispatchWorkgroups(cols);
        pass2.end();

        device.queue.submit([encoder.finish()]);
    }

    const readEncoder = device.createCommandEncoder();
    readEncoder.copyBufferToBuffer(thetaBuffer, 0, readbackBuffer, 0, thetaInit.byteLength);
    device.queue.submit([readEncoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    await readbackBuffer.mapAsync(GPUMapMode.READ);
    const finalTheta = new Float32Array(readbackBuffer.getMappedRange().slice(0));
    readbackBuffer.unmap();

    const trainTimeMs = performance.now() - tTrainStart;
    [paramBuffer, xBuffer, yBuffer, thetaBuffer, errorBuffer, readbackBuffer].forEach(b => b.destroy());
    device.destroy();

    const metrics = evaluateMetrics(X, y, finalTheta, N, cols);
    return {
        initTimeMs, transferTimeMs, trainTimeMs,
        perEpochMs: trainTimeMs / epochs,
        mse: metrics.mse, r2: metrics.r2,
        adapterInfo: adapter.info ? `${adapter.info.vendor} ${adapter.info.architecture}` : "Intel UHD Graphics"
    };
}

async function runTFJS(X, y, N, cols, epochs, alpha) {
    await tf.setBackend("webgl");
    await tf.ready();

    const tTransferStart = performance.now();
    const xTensor = tf.tensor2d(X, [N, cols]);
    const yTensor = tf.tensor2d(y, [N, 1]);
    let thetaVar = tf.variable(tf.zeros([cols, 1]));
    const transferTimeMs = performance.now() - tTransferStart;

    const tTrainStart = performance.now();
    for (let e = 0; e < epochs; e++) {
        tf.tidy(() => {
            const preds = tf.matMul(xTensor, thetaVar);
            const err = tf.sub(preds, yTensor);
            const grad = tf.div(tf.matMul(xTensor, err, true, false), N);
            thetaVar.assign(tf.sub(thetaVar, tf.mul(grad, alpha)));
        });
    }
    const finalTheta = await thetaVar.data();
    const trainTimeMs = performance.now() - tTrainStart;

    xTensor.dispose();
    yTensor.dispose();
    thetaVar.dispose();

    const metrics = evaluateMetrics(X, y, finalTheta, N, cols);
    return {
        transferTimeMs, trainTimeMs,
        perEpochMs: trainTimeMs / epochs,
        mse: metrics.mse, r2: metrics.r2
    };
}

async function executeScenario(scenarioKey, epochs) {
    const alpha = 0.1;
    const status = document.getElementById("status");
    const tbody = document.getElementById("resultsBody");

    let label, data;
    if (scenarioKey.startsWith("syn_")) {
        const [, nStr, dStr] = scenarioKey.split("_");
        const N = parseInt(nStr);
        const D = parseInt(dStr);
        label = `Sintético (${N.toLocaleString()}×${D})`;
        status.textContent = `Generando ${label}...`;
        await new Promise(r => setTimeout(r, 20));
        data = generateDataset(N, D);
    } else {
        const key = scenarioKey.replace("real_", "");
        status.textContent = `Cargando dataset real (${key})...`;
        data = await loadRealDataset(key);
        label = data.name;
    }

    status.textContent = `Ejecutando WebGPU + WGSL en ${label}...`;
    const resWGPU = await runWebGPU(data.X, data.y, data.N, data.cols, epochs, alpha);

    status.textContent = `Ejecutando TensorFlow.js (WebGL) en ${label}...`;
    const resTFJS = await runTFJS(data.X, data.y, data.N, data.cols, epochs, alpha);

    const speedup = (resTFJS.trainTimeMs / resWGPU.trainTimeMs).toFixed(2);
    const row = document.createElement("tr");
    row.innerHTML = `
        <td><strong>${label}</strong></td>
        <td>${data.N.toLocaleString()} × ${data.D}</td>
        <td>${resWGPU.initTimeMs.toFixed(2)} ms</td>
        <td>${resWGPU.transferTimeMs.toFixed(2)} ms</td>
        <td><strong>${resWGPU.trainTimeMs.toFixed(2)} ms</strong> (${resWGPU.perEpochMs.toFixed(4)} ms/ép)</td>
        <td>${resTFJS.trainTimeMs.toFixed(2)} ms (${resTFJS.perEpochMs.toFixed(4)} ms/ép)</td>
        <td><strong>${speedup}x</strong></td>
        <td>${resWGPU.mse.toFixed(6)} / ${resTFJS.mse.toFixed(6)}</td>
        <td>${resWGPU.r2.toFixed(5)}</td>
    `;
    tbody.appendChild(row);
    status.textContent = `Completado: ${label} | GPU: ${resWGPU.adapterInfo}`;
}

document.getElementById("btnRun").addEventListener("click", async () => {
    const key = document.getElementById("selectScenario").value;
    const epochs = parseInt(document.getElementById("inputEpochs").value);
    try {
        await executeScenario(key, epochs);
    } catch (err) {
        document.getElementById("status").textContent = `Error: ${err.message}`;
        console.error(err);
    }
});

document.getElementById("btnSuite").addEventListener("click", async () => {
    const epochs = parseInt(document.getElementById("inputEpochs").value);
    const scenarios = [
        "syn_1000_10", "syn_10000_10", "syn_100000_10",
        "syn_100000_50", "syn_100000_100", "syn_1000000_50",
        "real_bike", "real_news"
    ];
    document.getElementById("resultsBody").innerHTML = "";
    try {
        for (const sc of scenarios) {
            await executeScenario(sc, epochs);
            await new Promise(r => setTimeout(r, 300));
        }
        document.getElementById("status").textContent = "¡Suite completa finalizada (8 escenarios)!";
    } catch (err) {
        document.getElementById("status").textContent = `Error: ${err.message}`;
        console.error(err);
    }
});