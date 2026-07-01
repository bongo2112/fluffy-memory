Here's a comprehensive Docker-based testing setup for `@vladmandic/human` with face detection, face match, face ID, and multi-threading on CPU.

## One-Liner Commands (Quick Start)

```bash
# 1. Create project structure
mkdir -p human-test/{src,samples} && cd human-test

# 2. Download a sample face image (or put your own images in samples/)
curl -sL "https://upload.wikimedia.org/wikipedia/commons/thumb/0/05/Devon_Murray_Cropped.jpg/220px-Devon_Murray_Cropped.jpg" -o samples/face1.jpg && curl -sL "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8d/President_Barack_Obama.jpg/220px-President_Barack_Obama.jpg" -o samples/face2.jpg

# 3. Create Dockerfile
cat > Dockerfile << 'EOF'
FROM node:20-slim

# Install system dependencies for canvas/sharp (image processing on CPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 make g++ \
    libcairo2-dev libpango1.0-dev libjpeg-dev libgif-dev librsvg2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install @vladmandic/human (CPU-only, no CUDA)
RUN npm init -y && \
    npm install @vladmandic/human @vladmandic/tfjs @vladmandic/tfjs-node

COPY src/ ./src/
COPY samples/ ./samples/

ENV NODE_ENV=production
ENV HUMAN_BACKEND=cpu

CMD ["node", "src/test.js"]
EOF

# 4. Create test script
cat > src/test.js << 'JSEOF'
const fs = require('fs');
const path = require('path');
const Human = require('@vladmandic/human').default;

// Configure Human for CPU with multi-threading
const config = {
  modelBasePath: 'https://cdn.jsdelivr.net/npm/@vladmandic/human/models/',
  backend: { name: 'cpu' },
  // Enable multi-threading
  thread: true,
  debug: true,
  face: {
    enabled: true,
    detector: { enabled: true, rotation: true, maxDetected: 10 },
    mesh: { enabled: true },
    description: { enabled: true }, // For face descriptors/ID
    iris: { enabled: true },
    emotion: { enabled: true },
    antispoof: { enabled: true },
    liveness: { enabled: true }
  },
  body: { enabled: false },
  hand: { enabled: false },
  object: { enabled: false }
};

async function loadHuman() {
  console.log('Initializing Human library...');
  const human = new Human(config);
  
  console.log('Loading models...');
  await human.load();
  console.log('Models loaded successfully!');
  
  // Check threading status
  const envInfo = human.env;
  console.log('\n=== Environment Info ===');
  console.log('Backend:', envInfo.backends);
  console.log('Threads:', human.config.thread);
  console.log('TFJS version:', human.tf.version_core);
  
  return human;
}

async function detectFace(human, imagePath) {
  console.log(`\n=== Detecting face in: ${imagePath} ===`);
  const buffer = fs.readFileSync(imagePath);
  const tensor = human.tf.node.decodeImage(buffer, 3);
  
  const result = await human.detect(tensor);
  human.tf.dispose(tensor);
  
  console.log(`Faces detected: ${result.face.length}`);
  
  if (result.face.length > 0) {
    const face = result.face[0];
    console.log('Face details:');
    console.log(`  - Confidence: ${face.boxScore?.toFixed(3)}`);
    console.log(`  - Bounding box: x=${face.box[0].toFixed(0)}, y=${face.box[1].toFixed(0)}, w=${face.box[2].toFixed(0)}, h=${face.box[3].toFixed(0)}`);
    console.log(`  - Age: ${face.age?.toFixed(1)} (gender: ${face.gender}, confidence: ${face.genderScore?.toFixed(2)})`);
    console.log(`  - Emotion: ${face.emotion?.[0]?.emotion} (${face.emotion?.[0]?.score?.toFixed(2)})`);
    console.log(`  - Antispoof: ${face.antispoof?.toFixed(3)}`);
    console.log(`  - Liveness: ${face.liveness?.toFixed(3)}`);
    console.log(`  - Descriptor length: ${face.embedding?.length || 0}`);
    
    return result;
  }
  return null;
}

function faceMatch(embedding1, embedding2) {
  // Calculate cosine similarity between two face descriptors
  if (!embedding1 || !embedding2) return -1;
  
  let dot = 0, mag1 = 0, mag2 = 0;
  for (let i = 0; i < embedding1.length; i++) {
    dot += embedding1[i] * embedding2[i];
    mag1 += embedding1[i] * embedding1[i];
    mag2 += embedding2[i] * embedding2[i];
  }
  const similarity = dot / (Math.sqrt(mag1) * Math.sqrt(mag2));
  return similarity;
}

async function main() {
  const human = await loadHuman();
  
  // Warm up
  console.log('\nWarming up...');
  await human.warmup();
  
  // Get sample images
  const samplesDir = path.join(__dirname, '..', 'samples');
  const files = fs.readdirSync(samplesDir).filter(f => /\.(jpg|jpeg|png)$/i.test(f));
  
  if (files.length < 1) {
    console.log('No sample images found in samples/ directory');
    return;
  }
  
  // Detect faces in all images
  const detections = [];
  for (const file of files) {
    const imagePath = path.join(samplesDir, file);
    const result = await detectFace(human, imagePath);
    if (result && result.face.length > 0) {
      detections.push({ file, result });
    }
  }
  
  // Face Matching / Face ID test
  console.log('\n=== Face Matching / Face ID Test ===');
  if (detections.length >= 2) {
    for (let i = 0; i < detections.length; i++) {
      const embedding1 = detections[i].result.face[0].embedding;
      for (let j = i + 1; j < detections.length; j++) {
        const embedding2 = detections[j].result.face[0].embedding;
        const similarity = faceMatch(embedding1, embedding2);
        const match = similarity > 0.5 ? 'SAME PERSON' : 'DIFFERENT';
        console.log(`\nComparing ${detections[i].file} vs ${detections[j].file}:`);
        console.log(`  Similarity: ${similarity.toFixed(4)}`);
        console.log(`  Result: ${match}`);
      }
    }
  }
  
  // Print performance info
  console.log('\n=== Performance Metrics ===');
  console.log('Last detection perf:', human.performance);
  
  console.log('\n=== Test Complete ===');
}

main().catch(err => {
  console.error('Error:', err);
  process.exit(1);
});
JSEOF

# 5. Build and run
docker build -t human-test . && docker run --rm -v "$(pwd)/samples:/app/samples" human-test
```

## Alternative: Single Docker Run (No Local Files)

If you just want to pull and run a quick test:

```bash
docker run --rm -it node:20-slim bash -c "apt-get update && apt-get install -y python3 make g++ libcairo2-dev libpango1.0-dev libjpeg-dev libgif-dev librsvg2-dev && npm init -y && npm install @vladmandic/human @vladmandic/tfjs @vladmandic/tfjs-node && node -e \"
const Human = require('@vladmandic/human').default;
const human = new Human({
  modelBasePath: 'https://cdn.jsdelivr.net/npm/@vladmandic/human/models/',
  backend: { name: 'cpu' },
  thread: true,
  debug: true,
  face: { detector: { enabled: true }, description: { enabled: true }, mesh: { enabled: true } },
  body: { enabled: false }, hand: { enabled: false }, object: { enabled: false }
});
human.load().then(() => human.warmup()).then(() => {
  console.log('=== Human Ready ===');
  console.log('Backend:', human.env.backends);
  console.log('Threads:', human.config.thread);
  console.log('Models loaded. Ready for face detection!');
});
\""
```

## What Each Test Does

| Test | Description |
|------|-------------|
| **Face Detection** | Detects faces, returns bounding boxes, keypoints, age/gender |
| **Face Match** | Compares two face descriptors using cosine similarity |
| **Face ID** | Uses `face.embedding` (256-dim descriptor) for identification |
| **Multi-thread** | `thread: true` enables CPU multi-threading via tfjs-node threads |

## To Test Your Own Images

```bash
# Just put your images in samples/ directory and rebuild
docker run --rm -v "$(pwd)/samples:/app/samples" human-test
```

The multi-threading is handled by `@vladmandic/tfjs-node` which uses worker threads automatically when `thread: true` is set. On CPU, this parallelizes the tensor operations across cores.