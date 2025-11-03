## Assignment 3
## Assignment 3

# Terminal 1 — run with mounts so artifacts persist on host
cd /Users/Louie/sps_genai/assignment3
docker build -t a3-gan .
docker run --rm -p 8000:8000 \
  -v "$PWD/outputs:/app/outputs" \
  -v "$PWD/checkpoints:/app/checkpoints" \
  -v "$PWD/data:/app/data" \
  a3-gan

# (FastAPI docs available at http://localhost:8000/docs)

# Terminal 2 — drive the API to create artifacts
cd /Users/Louie/sps_genai/assignment3

# health
curl -s http://localhost:8000/ | python3 -m json.tool

# train (creates ./checkpoints/gan_epoch_XXX.pt on host; downloads MNIST to ./data on first run)
curl -s -X POST http://localhost:8000/gan/train \
  -H "Content-Type: application/json" \
  -d '{"epochs":10,"batch_size":128,"z_dim":100}' | python3 -m json.tool

# sample (writes ./outputs/samples_api.png on host)
curl -s "http://localhost:8000/gan/sample?num=64" | python3 -m json.tool

# verify on host
ls -lh checkpoints
ls -lh outputs
open outputs/samples_api.png   # macOS preview
