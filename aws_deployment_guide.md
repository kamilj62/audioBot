# AudioBot deployment on AWS EC2

AudioBot uses Docker on EC2 and serves visitors over HTTPS through Cloudflare Tunnel. Review AWS billing for the instance, storage, and network usage before provisioning.

## Prerequisites
- An AWS account and a Cloudflare account with access to the demo hostname.
- `GEMINI_API_KEY` for chat. `OPENAI_API_KEY` is needed only for the optional OpenAI transcription provider.

---

## Step 1: Launch an EC2 instance

1. Log in to the [AWS Management Console](https://console.aws.amazon.com/).
2. Search for **EC2** and click **Launch Instance**.
3. **Name:** `Audio-Bot-Server`
4. **OS:** Select **Ubuntu** (22.04 or 24.04 LTS).
5. **Instance Type:** Choose an instance with enough memory for the container. The original deployment used `t2.micro`.
6. **Key Pair:** Create a new key pair, download the `.pem` file, and keep it safe.
7. **Network Settings:** 
   - If using SSH, restrict inbound port 22 to your administrative IP range.
   - The host's outbound tunnel carries web traffic. Keep application ingress on ports 80 and 7860 closed.
8. Click **Launch Instance**.

---

## Step 2: Connect to your Server

Open your terminal (on your Mac) and run:
```bash
chmod 400 your-key.pem
ssh -i "your-key.pem" ubuntu@your-instance-public-ip
```

---

## Step 3: Install Docker & Setup Memory Protection

Once logged into your AWS server, run these commands to install Docker and set up **Swap Space** (this prevents the 1GB RAM from crashing):

```bash
# 1. Setup Swap Space (2GB)
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# 2. Install Docker
sudo apt-get update
sudo apt-get install -y docker.io docker-compose
sudo usermod -aG docker ubuntu
# Log out and log back in for docker permissions to take effect
exit
```

---

## Step 4: Deploy the Bot

1. Prepare a Git checkout of the approved revision on the server.
2. **Log back in** to the server:
   ```bash
   ssh -i "your-key.pem" ubuntu@your-instance-public-ip
   ```
3. **Create a `.env` file** on the server:
   ```bash
   cd Audio-Bot
   nano .env
   ```
   Paste your keys:
   ```env
   GEMINI_API_KEY=your_gemini_key_here
   STT_PROVIDER=google
   USE_LOCAL_WHISPER=False
   ```
   Keep the file out of Git and restrict its permissions.
   Set `STT_PROVIDER=openai` and add `OPENAI_API_KEY` only if you want OpenAI transcription.

4. **Start the Bot:**
   ```bash
   sudo docker-compose up -d --build
   ```

---

## Step 5: Verify the Cloudflare Tunnel route

The Cloudflare Tunnel service runs on the EC2 host. Its public hostname, `audiobot.getformcheck.com`, routes to `http://127.0.0.1:80`. Docker Compose binds that loopback port to the Gradio container on port 7860. Verify the local origin on the host and the HTTPS page from outside AWS.

## Validate a candidate before restarting production

Build from the reviewed release directory and assign a unique image tag. The candidate tests and startup check need no API credentials. Keep the production service on its current image during validation.

```sh
DOCKER_BUILDKIT=0 docker build -t audio-bot:candidate .
docker run --rm --network none audio-bot:candidate python -m unittest discover -s tests -v
docker run --rm --network none audio-bot:candidate python -m pip check
```

Before cutover, record the running container ID and image ID and confirm that the rollback tag resolves to the running image. Use the existing production Compose project and environment file, a separate override selecting the validated candidate image, and `up -d --no-build --pull never --no-deps audio-bot`. Verify the loopback origin and public HTTPS page after cutover. For rollback, select the recorded rollback image and original Compose file with the same project name. The Cloudflare hostname and tunnel configuration do not need to change.

## Troubleshooting

- **Out of Memory:** If the build fails on the server, build the image on your computer first, push it to **Docker Hub** or **AWS ECR**, and then pull it on the server.
- **Origin unavailable:** On the EC2 host, check `curl -fsS http://127.0.0.1:80/` and the container logs. If the origin responds but HTTPS fails, check the Cloudflare connector and hostname route.

> [!IMPORTANT]
> **Memory usage**
> Keep `USE_LOCAL_WHISPER=False` on the small instance. Remote transcription avoids loading the local Whisper model.
