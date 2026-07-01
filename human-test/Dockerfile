FROM node:20-slim

# Install system dependencies for canvas and tfjs-node native build
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 make g++ \
    libcairo2-dev libpango1.0-dev libjpeg-dev libgif-dev librsvg2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install @vladmandic/human and native tfjs-node for CPU multi-threading
RUN npm init -y && \
    npm install @vladmandic/human @tensorflow/tfjs @tensorflow/tfjs-node

COPY src/ ./src/
COPY samples/ ./samples/

ENV NODE_ENV=production

CMD ["node", "src/test.js"]