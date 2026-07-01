const fs = require('fs');
const path = require('path');
// Force load native TFJS Node bindings for CPU multi-threading & XNNPACK
require('@tensorflow/tfjs-node'); 
const Human = require('@vladmandic/human').default;

// Configure Human for CPU with multi-threading
const config = {
  modelBasePath: 'https://cdn.jsdelivr.net/npm/@vladmandic/human/models/',
  backend: { name: 'tensorflow' }, // 'tensorflow' uses the native tfjs-node backend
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
  
  console.log('\n=== Environment Info ===');
  console.log('Backend:', human.env.backends);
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
  if (!embedding1 || !embedding2) return -1;
  let dot = 0, mag1 = 0, mag2 = 0;
  for (let i = 0; i < embedding1.length; i++) {
    dot += embedding1[i] * embedding2[i];
    mag1 += embedding1[i] * embedding1[i];
    mag2 += embedding2[i] * embedding2[i];
  }
  return dot / (Math.sqrt(mag1) * Math.sqrt(mag2));
}

async function main() {
  const human = await loadHuman();
  
  console.log('\nWarming up...');
  await human.warmup();
  
  const samplesDir = path.join(__dirname, '..', 'samples');
  const files = fs.readdirSync(samplesDir).filter(f => /\.(jpg|jpeg|png)$/i.test(f));
  
  if (files.length < 1) {
    console.log('No sample images found in samples/ directory');
    return;
  }
  
  const detections = [];
  for (const file of files) {
    const imagePath = path.join(samplesDir, file);
    const result = await detectFace(human, imagePath);
    if (result && result.face.length > 0) {
      detections.push({ file, result });
    }
  }
  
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
  
  console.log('\n=== Performance Metrics ===');
  console.log('Last detection perf:', human.performance);
  console.log('\n=== Test Complete ===');
}

main().catch(err => {
  console.error('Error:', err);
  process.exit(1);
});