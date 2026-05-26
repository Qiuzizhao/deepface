/**
 * AI FaceSwap - Lightweight Browser-based Solution
 * Powered by ONNX Runtime Web & MediaPipe
 */

// --- 配置与常量 ---
const CONFIG = {
    MODELS: {
        FACE_LANDMARKER: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        MOBILE_FACENET: './models/mobilefacenet_uint8.onnx', // 需要用户准备模型文件
        INSWAPPER: './models/inswapper_128_uint8.onnx'     // 需要用户准备模型文件
    },
    FACE_SIZE: 128,
    MODEL_STATUS: {
        LOADING: 'LOADING',
        READY: 'READY',
        ERROR: 'ERROR'
    }
};

// --- 全局变量 ---
let faceLandmarker;
let mobileFaceNetSession;
let inswapperSession;
let sourceImage = null;
let targetImage = null;

// --- DOM 元素 ---
const DOM = {
    statusIndicator: document.querySelector('#model-status span:first-child'),
    statusText: document.querySelector('#model-status span:last-child'),
    sourceUpload: document.getElementById('source-upload'),
    targetUpload: document.getElementById('target-upload'),
    sourceFile: document.getElementById('source-file'),
    targetFile: document.getElementById('target-file'),
    sourcePreview: document.getElementById('source-preview'),
    targetPreview: document.getElementById('target-preview'),
    startBtn: document.getElementById('start-btn'),
    mainCanvas: document.getElementById('main-canvas'),
    loadingOverlay: document.getElementById('loading-overlay'),
    placeholderText: document.getElementById('placeholder-text'),
    downloadBtn: document.getElementById('download-btn')
};

// --- 初始化 ---
async function init() {
    updateStatus(CONFIG.MODEL_STATUS.LOADING, '正在初始化模型...');
    
    try {
        // 1. 初始化 MediaPipe Face Landmarker
        const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3');
        const filesetResolver = await vision.FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
        );
        faceLandmarker = await vision.FaceLandmarker.createFromOptions(filesetResolver, {
            baseOptions: { modelAssetPath: CONFIG.MODELS.FACE_LANDMARKER },
            runningMode: "IMAGE",
            numFaces: 5
        });

        // 2. 初始化 ONNX Sessions (WASM)
        ort.env.wasm.numThreads = navigator.hardwareConcurrency || 4;
        ort.env.wasm.simd = true;

        // 注意：这里尝试加载本地模型，如果不存在会报错
        // 提示用户如何放置模型文件
        try {
            mobileFaceNetSession = await ort.InferenceSession.create(CONFIG.MODELS.MOBILE_FACENET, { executionProviders: ['wasm'] });
            inswapperSession = await ort.InferenceSession.create(CONFIG.MODELS.INSWAPPER, { executionProviders: ['wasm'] });
            updateStatus(CONFIG.MODEL_STATUS.READY, '模型已就绪');
        } catch (e) {
            console.warn('本地 ONNX 模型加载失败，请确保 models 文件夹下有对应的模型文件。', e);
            updateStatus(CONFIG.MODEL_STATUS.ERROR, '模型文件缺失 (请检查控制台)');
        }

    } catch (error) {
        console.error('初始化失败:', error);
        updateStatus(CONFIG.MODEL_STATUS.ERROR, '初始化失败');
    }
}

// --- 辅助函数 ---
function updateStatus(status, text) {
    DOM.statusText.innerText = text;
    DOM.statusIndicator.className = 'w-2 h-2 rounded-full shadow-lg ';
    
    if (status === CONFIG.MODEL_STATUS.READY) {
        DOM.statusIndicator.classList.add('bg-green-500', 'shadow-[0_0_8px_rgba(34,197,94,0.8)]');
    } else if (status === CONFIG.MODEL_STATUS.LOADING) {
        DOM.statusIndicator.classList.add('bg-yellow-500', 'shadow-[0_0_8px_rgba(234,179,8,0.8)]');
    } else {
        DOM.statusIndicator.classList.add('bg-red-500', 'shadow-[0_0_8px_rgba(239,68,68,0.8)]');
    }
}

// --- 事件监听 ---
DOM.sourceUpload.onclick = () => DOM.sourceFile.click();
DOM.targetUpload.onclick = () => DOM.targetFile.click();

DOM.sourceFile.onchange = (e) => handleFileUpload(e, 'source');
DOM.targetFile.onchange = (e) => handleFileUpload(e, 'target');

async function handleFileUpload(event, type) {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
            if (type === 'source') {
                sourceImage = img;
                DOM.sourcePreview.innerHTML = `<img src="${e.target.result}" class="max-w-full max-h-full object-contain">`;
            } else {
                targetImage = img;
                DOM.targetPreview.innerHTML = `<img src="${e.target.result}" class="max-w-full max-h-full object-contain">`;
                // 在主画布上显示预览
                drawToMainCanvas(img);
            }
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function drawToMainCanvas(img) {
    DOM.placeholderText.classList.add('hidden');
    DOM.mainCanvas.width = img.width;
    DOM.mainCanvas.height = img.height;
    const ctx = DOM.mainCanvas.getContext('2d');
    ctx.drawImage(img, 0, 0);
}

// --- 核心业务逻辑 ---
DOM.startBtn.onclick = async () => {
    if (!sourceImage || !targetImage) {
        alert('请先上传源人脸图和背景图');
        return;
    }

    if (!inswapperSession || !mobileFaceNetSession) {
        alert('模型尚未加载成功，请检查模型文件是否存放在 models 目录下');
        return;
    }

    DOM.loadingOverlay.classList.remove('hidden');
    
    try {
        // 1. 检测源人脸特征
        const sourceFaceData = await getFaceEmbedding(sourceImage);
        if (!sourceFaceData) throw new Error('未能识别源图中的人脸');

        // 2. 检测目标图中所有人脸
        const targetFaces = await detectFaces(targetImage);
        if (targetFaces.length === 0) throw new Error('未能识别目标图中的人脸');

        // 3. 循环执行换脸
        const resultCanvas = document.createElement('canvas');
        resultCanvas.width = targetImage.width;
        resultCanvas.height = targetImage.height;
        const ctx = resultCanvas.getContext('2d');
        ctx.drawImage(targetImage, 0, 0);

        for (const face of targetFaces) {
            const swappedFace = await performFaceSwap(face, sourceFaceData.embedding, targetImage);
            // 将换好的脸贴回原图 (这里需要仿射变换逆矩阵)
            pasteFaceBack(ctx, swappedFace, face);
        }

        // 4. 显示结果
        const finalCtx = DOM.mainCanvas.getContext('2d');
        finalCtx.drawImage(resultCanvas, 0, 0);
        DOM.downloadBtn.classList.remove('hidden');

    } catch (error) {
        alert('执行失败: ' + error.message);
        console.error(error);
    } finally {
        DOM.loadingOverlay.classList.add('hidden');
    }
};

/**
 * 提取人脸特征向量 (MobileFaceNet)
 */
async function getFaceEmbedding(img) {
    const results = await faceLandmarker.detect(img);
    if (!results.faceLandmarks || results.faceLandmarks.length === 0) return null;

    // 对齐并裁剪人脸 (128x128)
    const alignedFace = alignAndCropFace(img, results.faceLandmarks[0], 128);
    
    // 转换为 Tensor [1, 3, 112, 112] (MobileFaceNet 通常需要 112x112)
    const tensor = preprocessForEmbedding(alignedFace);
    const output = await mobileFaceNetSession.run({ 'input': tensor });
    
    return {
        embedding: output.output.data,
        landmarks: results.faceLandmarks[0]
    };
}

/**
 * 检测图中所有脸
 */
async function detectFaces(img) {
    const results = await faceLandmarker.detect(img);
    return results.faceLandmarks || [];
}

/**
 * 执行换脸推理 (Inswapper)
 */
async function performFaceSwap(targetLandmarks, sourceEmbedding, fullTargetImg) {
    // 1. 对齐目标脸
    const alignedTarget = alignAndCropFace(fullTargetImg, targetLandmarks, 128);
    
    // 2. 准备输入 [1, 3, 128, 128]
    const targetTensor = preprocessForInswapper(alignedTarget);
    
    // 3. 运行推理
    const feeds = {
        'target': targetTensor,
        'source_embedding': new ort.Tensor('float32', sourceEmbedding, [1, 512])
    };
    
    const output = await inswapperSession.run(feeds);
    return postprocessInswapperOutput(output.output.data);
}

// --- 图像处理辅助函数 (简化版) ---

function alignAndCropFace(img, landmarks, size) {
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    
    // 这里应该是复杂的仿射变换，简化演示：直接根据外包围盒裁剪
    // 实际项目中需要使用双眼、鼻尖、嘴角进行标准对齐
    const box = getBoundingBox(landmarks, img.width, img.height);
    ctx.drawImage(img, box.x, box.y, box.w, box.h, 0, 0, size, size);
    
    return canvas;
}

function getBoundingBox(landmarks, w, h) {
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const lm of landmarks) {
        minX = Math.min(minX, lm.x);
        minY = Math.min(minY, lm.y);
        maxX = Math.max(maxX, lm.x);
        maxY = Math.max(maxY, lm.y);
    }
    const width = (maxX - minX) * w;
    const height = (maxY - minY) * h;
    const centerX = (minX + maxX) / 2 * w;
    const centerY = (minY + maxY) / 2 * h;
    
    // 扩大一点范围
    const side = Math.max(width, height) * 1.5;
    return {
        x: centerX - side / 2,
        y: centerY - side / 2,
        w: side,
        h: side
    };
}

function preprocessForInswapper(canvas) {
    const ctx = canvas.getContext('2d');
    const imageData = ctx.getImageData(0, 0, 128, 128);
    const data = new Float32Array(1 * 3 * 128 * 128);
    
    // HWC to NCHW, Normalized to [0, 1] or [-1, 1] depending on model
    for (let i = 0; i < 128 * 128; i++) {
        data[i] = (imageData.data[i * 4] - 127.5) / 127.5; // R
        data[i + 128 * 128] = (imageData.data[i * 4 + 1] - 127.5) / 127.5; // G
        data[i + 2 * 128 * 128] = (imageData.data[i * 4 + 2] - 127.5) / 127.5; // B
    }
    return new ort.Tensor('float32', data, [1, 3, 128, 128]);
}

function preprocessForEmbedding(canvas) {
    // 类似于 preprocessForInswapper，但通常是 112x112
    return preprocessForInswapper(canvas); // 简化处理
}

function postprocessInswapperOutput(data) {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    const imageData = ctx.createImageData(128, 128);
    
    for (let i = 0; i < 128 * 128; i++) {
        imageData.data[i * 4] = data[i] * 127.5 + 127.5;
        imageData.data[i * 4 + 1] = data[i + 128 * 128] * 127.5 + 127.5;
        imageData.data[i * 4 + 2] = data[i + 2 * 128 * 128] * 127.5 + 127.5;
        imageData.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(imageData, 0, 0);
    return canvas;
}

function pasteFaceBack(ctx, swappedFace, landmarks) {
    const box = getBoundingBox(landmarks, ctx.canvas.width, ctx.canvas.height);
    // 简单的贴图，实际应用需要羽化遮罩和颜色校正
    ctx.drawImage(swappedFace, box.x, box.y, box.w, box.h);
}

// 下载功能
DOM.downloadBtn.onclick = () => {
    const link = document.createElement('a');
    link.download = 'faceswap-result.png';
    link.href = DOM.mainCanvas.toDataURL();
    link.click();
};

// 启动
init();
