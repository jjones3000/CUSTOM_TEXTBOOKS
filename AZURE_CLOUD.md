# Azure Cloud

Operational notes for Azure: REDACTED TLS / Key Vault, VM-based FastAPI deploys, and containerized AKS deploys.

**Placeholders.** Replace `{env}` with the target environment (`dev`, `staging`, `prod`, etc.) and `{pfx-password}` with the PKCS#12 export password. VM / AKS examples below use resource group `cdc_testing` and related names from the Firm Initiative deploy; substitute yours if they differ.

Do not put API keys, ACR tokens, or passwords in this file. Export them in the shell or pull them from Key Vault.

---

## Contents

1. [SSL certificate (REDACTED / Key Vault)](#1-ssl-certificate-REDACTED--key-vault)
    - [Architecture](#architecture)
    - [Check for a wildcard first](#check-for-a-wildcard-first)
    - [New subdomain process](#new-subdomain-process)
    - [Where the Let's Encrypt certificate is created](#where-the-lets-encrypt-certificate-is-created)
    - [What Certbot produces](#what-certbot-produces)
    - [Where the certificate goes in Azure](#where-the-certificate-goes-in-azure)
    - [How the web application uses it](#how-the-web-application-uses-it)
    - [Listener, routing rule, and backend](#listener-routing-rule-and-backend)
    - [Renew an existing TLS cert](#renew-an-existing-tls-cert)
2. [Deploy FastAPI to an Azure VM](#2-deploy-fastapi-to-an-azure-vm)
3. [Assign an Azure DNS name (no custom domain)](#3-assign-an-azure-dns-name-no-custom-domain)
4. [Register a custom domain (optional)](#4-register-a-custom-domain-optional)
5. [Containerized deployment (Docker, ACR, AKS)](#5-containerized-deployment-docker-acr-aks)
6. [Docker command cheat sheet](#6-docker-command-cheat-sheet)

---

## 1. SSL certificate (REDACTED / Key Vault)

TLS for `*.REDACTED.ai` is a **manual, out-of-band** process. There is **no** `ssl-cert-{env}` secret resource defined in Terraform. You do not create the Let's Encrypt certificate inside Cloudflare, and you do not install it on the web app. The chain is:

**Cloudflare → Let's Encrypt / Certbot → Azure Key Vault → Azure Application Gateway → your web app**

That matches Microsoft's recommended Application Gateway + Key Vault integration. Application Gateway re-polls Key Vault certificates roughly every 4 hours; propagation is not instant or event-driven.

### Architecture

```
Cloudflare DNS
      │
      ▼
Let's Encrypt / Certbot   (issues the cert after DNS-01)
      │
      ▼
PFX (legacy PKCS#12)
      │
      ▼
Azure Key Vault           (stores cert + private key)
      │
      ▼
Azure Application Gateway (HTTPS listener; TLS terminates here)
      │
      ▼
Your web application      (backend; usually HTTP inside the VNet)
```

Cloudflare's role is **domain-control verification** (the `_acme-challenge` TXT record), not certificate creation.

### Check for a wildcard first

Before requesting a new certificate, inspect the existing cert in Key Vault and see which names it covers.

If the organization already has a wildcard for `*.REDACTED.ai`, that cert already covers `portal.REDACTED.ai`, `app.REDACTED.ai`, `api.REDACTED.ai`, `foo.REDACTED.ai`, and so on. Application Gateway supports wildcard certificates. You would **not** request another Let's Encrypt cert just because you added a new subdomain.

### New subdomain process

Example hostname: `portal.REDACTED.ai`.

```
1. Cloudflare
   Create portal.REDACTED.ai DNS record
                 │
                 ▼
2. Certbot / Let's Encrypt
   Request certificate for portal.REDACTED.ai
                 │
                 ▼
3. Cloudflare
   Temporarily create _acme-challenge TXT record
                 │
                 ▼
4. Let's Encrypt
   Verifies DNS → issues certificate
                 │
                 ▼
5. Convert certificate to .PFX
                 │
                 ▼
6. Azure Key Vault
   Import .PFX certificate
                 │
                 ▼
7. Azure Application Gateway
   HTTPS listener for portal.REDACTED.ai
   references certificate in Key Vault
                 │
                 ▼
8. Your Azure web application
```

Skip steps 2–6 if a wildcard already covers the hostname. You still need the Cloudflare DNS record (step 1) and an Application Gateway listener / routing rule (steps 7–8).

### Where the Let's Encrypt certificate is created

Certbot is run **manually** (workstation, WSL, admin VM — anywhere Certbot is installed), not by Cloudflare.

```bash
certbot certonly \
  --manual \
  --preferred-challenges dns \
  -d portal.REDACTED.ai
```

Certbot asks Let's Encrypt for a cert for `portal.REDACTED.ai`. Let's Encrypt requires proof of control of `REDACTED.ai` via a DNS TXT record, typically:

| Field | Example |
| --- | --- |
| Type | TXT |
| Name | `_acme-challenge.portal` |
| Value | `xxxxxxxxxxxxxxxxxxxxxxxxx` |

Create that record in **Cloudflare → REDACTED.ai → DNS → Records**. Let's Encrypt checks DNS, sees the value, and issues the certificate.

### What Certbot produces

After validation, Certbot writes files including:

- `privkey.pem`
- `cert.pem`
- `chain.pem`
- `fullchain.pem`

Package the private key and full chain into a PFX. Key Vault / Application Gateway need the private key; Microsoft supports PFX for the HTTPS listener cert, and Key Vault requires the **legacy** PKCS#12 algorithm.

```bash
openssl pkcs12 -legacy -export \
  -inkey privkey.pem \
  -in fullchain.pem \
  -out REDACTED-portal.pfx \
  -passout pass:{pfx-password}
```

For env-scoped API certs the same idea uses `REDACTED-{env}.pfx` (see [Renew an existing TLS cert](#renew-an-existing-tls-cert)).

### Where the certificate goes in Azure

**Azure Key Vault** — not the web app.

```bash
az keyvault certificate import \
   --vault-name kv-REDACTED-{env} \
   --name REDACTED-tls-{env} \
   --file REDACTED-{env}.pfx \
   --password "{pfx-password}"
```

Example for development: vault `kv-REDACTED-dev`. In the portal: **Azure Portal → Key Vaults → kv-REDACTED-dev → Certificates**.

```
Let's Encrypt → certificate → PFX → Azure Key Vault
```

### How the web application uses it

The web app itself probably **does not** present the Let's Encrypt certificate. **Application Gateway** does. An HTTPS listener looks like:

| Setting | Value |
| --- | --- |
| Protocol | HTTPS |
| Port | 443 |
| Hostname | `portal.REDACTED.ai` |
| Certificate | Key Vault → `REDACTED-tls-...` |

Application Gateway then routes to the backend:

```
Browser
   │
   │ https://portal.REDACTED.ai
   ▼
Cloudflare DNS
   │
   │ resolves hostname
   ▼
Azure Application Gateway
   │
   │ TLS TERMINATES HERE
   │ (certificate from Key Vault)
   ▼
Backend Pool
   │
   ▼
Your web application
```

The browser's public TLS session is with Application Gateway, not necessarily with the app. That is why the certificate belongs on the Application Gateway HTTPS listener.

### Listener, routing rule, and backend

Creating the certificate is not enough. Application Gateway also needs to know that requests for `portal.REDACTED.ai` go to a particular backend:

```
HTTPS Listener
portal.REDACTED.ai:443
        │
        ▼
Routing Rule
        │
        ▼
Backend Pool
        │
        ▼
Your Azure Web App / Container / AKS service
```

Microsoft's model is exactly **listener → routing rule → backend**. A new public web app is these four pieces:

| Component | What you configure |
| --- | --- |
| Cloudflare | `portal.REDACTED.ai` → Application Gateway |
| Let's Encrypt | Certificate covering `portal.REDACTED.ai` (skip if a wildcard already covers it) |
| Azure Key Vault | Store the certificate and private key |
| Application Gateway | HTTPS listener + certificate + routing rule → your app |

Where Gateway, Cloudflare, DNS, Key Vault, and the app meet depends on the compute (App Service, AKS, Container Apps, VM, etc.). The TLS path above stays the same.

### Renew an existing TLS cert

For `api-{env}.REDACTED.ai`. Manual and out-of-band — there is no Terraform `ssl-cert-{env}` secret.

**1. Renew with certbot (manual DNS-01).** Add the `_acme-challenge` TXT record in Cloudflare DNS, then validate.

```bash
certbot certonly --manual --preferred-challenges dns -d api-{env}.REDACTED.ai
```

**2. Package as legacy PKCS#12.** Key Vault requires the legacy algorithm.

```bash
openssl pkcs12 -legacy -export -inkey privkey.pem -in fullchain.pem \
   -out REDACTED-{env}.pfx -passout pass:{pfx-password}
```

**3. Import to Key Vault.** Manual; not defined in Terraform.

```bash
az keyvault certificate import \
   --vault-name kv-REDACTED-{env} \
   --name REDACTED-tls-{env} \
   --file REDACTED-{env}.pfx \
   --password "{pfx-password}"
```

**4. Wait for Application Gateway to re-poll.** Roughly every 4 hours. Not instant or event-driven. No restart required. Allow up to ~4 hours.

**5. Verify the new certificate is active in Key Vault.**

```bash
az keyvault certificate show \
   --vault-name kv-REDACTED-{env} \
   --name REDACTED-tls-{env} \
   --query "attributes.expires" -o tsv
```

**6. Test externally** after Application Gateway has re-polled.

```bash
curl -vI https://api-{env}.REDACTED.ai/inference/health 2>&1 | grep "expire date"
```

---

## 2. Deploy FastAPI to an Azure VM

Goal: provision an Ubuntu VM, copy a local FastAPI project onto it, serve public HTTP(S) traffic, and terminate TLS. A registered domain is not required; Azure can assign a `*.cloudapp.azure.com` DNS name (see [section 3](#3-assign-an-azure-dns-name-no-custom-domain)).

**Assumptions.** Azure CLI is installed locally. You already have an Azure account. Example names:

| Parameter | Value |
| --- | --- |
| Resource group | `cdc_testing` |
| VM name | `firm-initiative-api` |
| NSG name | `vm-fi-nsg` |
| Admin user | `azureuser` |
| App port | `8000` |
| Local project path | `Downloads/langgraph_agent3` (adjust) |

### 1. Log in

```bash
az login
```

### 2. Create a Network Security Group (if it does not exist)

```bash
az network nsg create \
  --resource-group cdc_testing \
  --name vm-fi-nsg
```

### 3. Create the VM

```bash
az vm create \
  --resource-group cdc_testing \
  --name firm-initiative-api \
  --image Ubuntu2204 \
  --admin-username azureuser \
  --generate-ssh-keys \
  --nsg vm-fi-nsg
```

`--generate-ssh-keys` writes keys under `~/.ssh/` if you do not already have them.

### 4. Open the app port on the NSG

`az vm open-port` opens a port on the VM's associated NSG. To target `vm-fi-nsg` explicitly:

```bash
az network nsg rule create \
  --resource-group cdc_testing \
  --nsg-name vm-fi-nsg \
  --name AllowHTTPInbound \
  --priority 100 \
  --destination-port-ranges 8000 \
  --access Allow \
  --protocol Tcp \
  --direction Inbound
```

Also open 80 and 443 if Nginx will terminate TLS in front of Uvicorn:

```bash
az network nsg rule create \
  --resource-group cdc_testing \
  --nsg-name vm-fi-nsg \
  --name AllowWebInbound \
  --priority 110 \
  --destination-port-ranges 80 443 \
  --access Allow \
  --protocol Tcp \
  --direction Inbound
```

Equivalent shortcut (uses the NSG attached to the VM):

```bash
az vm open-port \
  --resource-group cdc_testing \
  --name firm-initiative-api \
  --port 8000
```

### 5. Get the public IP

```bash
public_ip=$(az vm list-ip-addresses \
  --resource-group cdc_testing \
  --name firm-initiative-api \
  --query "[].virtualMachine.network.publicIpAddresses[0].ipAddress" -o tsv)

echo "Public IP Address: $public_ip"
```

### 6. Copy project files to the VM (SCP)

From the local project directory:

```bash
scp -r * azureuser@${public_ip}:/home/azureuser/
```

Other options: `rsync -avz`, Azure Blob Storage + `azcopy`, or `git clone` on the VM.

SSH in:

```bash
ssh azureuser@${public_ip}
```

### 7. Install packages on the VM

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv nginx certbot python3-certbot-nginx
```

### 8. Create a venv and install dependencies

Adjust the project directory if files did not land under `/home/azureuser/`.

```bash
cd /home/azureuser
python3 -m venv --copies venv
source venv/bin/activate
pip install -r requirements.txt
```

### 9. Set secrets in the shell (do not commit them)

```bash
export OPENAI_API_KEY="your-key-here"
echo $OPENAI_API_KEY
```

Prefer Key Vault or a systemd `EnvironmentFile` over exporting keys in a shared notes file.

### 10. Run the FastAPI app

Foreground (useful for a first test):

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Production-style (multiple workers):

```bash
gunicorn main:app --workers 4 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

Local-only smoke test (does not need the NSG rule):

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000
```

### 11. Point Nginx at Uvicorn

If Certbot later complains about long `server_name` values, raise the hash bucket in `/etc/nginx/nginx.conf` inside the `http { }` block:

```nginx
server_names_hash_bucket_size 128;
```

Create the site config. Replace `SERVER_NAME` with the Azure-assigned FQDN from [section 3](#3-assign-an-azure-dns-name-no-custom-domain) (not the internal `*.internal.cloudapp.net` name).

```bash
sudo tee /etc/nginx/sites-available/fastapi <<EOF
server {
    listen 80;
    server_name SERVER_NAME;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }
}
EOF
```

Enable and reload:

```bash
sudo ln -s /etc/nginx/sites-available/fastapi /etc/nginx/sites-enabled
sudo nginx -t
sudo systemctl restart nginx
```

### 12. Issue TLS with Certbot (HTTP-01)

Certbot `--nginx` needs a **public** hostname you control via HTTP-01 (the Azure DNS label from section 3). Internal Azure hostnames will not work for Let's Encrypt.

```bash
sudo certbot --nginx \
  -d SERVER_NAME \
  --non-interactive --agree-tos --register-unsafely-without-email
```

Prefer registering with a real email (`--email you@example.com`) instead of `--register-unsafely-without-email` so expiry notices work.

### 13. Verify

After Uvicorn is listening on 8000 and Nginx/Certbot have run:

```bash
echo "App should be at https://SERVER_NAME"
curl -vI https://SERVER_NAME
```

### 14. Reconnect and restart (quick copy)

```bash
ssh azureuser@${public_ip}
source venv/bin/activate
export OPENAI_API_KEY="your-key-here"
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## 3. Assign an Azure DNS name (no custom domain)

Azure does not require you to register a domain. Attach a DNS label to the VM's public IP; the FQDN becomes `{dns-label}.{region}.cloudapp.azure.com`.

Find the public IP resource name, then set the label:

```bash
az network public-ip list \
  --resource-group cdc_testing \
  --query "[].{name:name, ip:ipAddress, dns:dnsSettings.fqdn}" -o table

az network public-ip update \
  --resource-group cdc_testing \
  --name PUBLIC_IP_RESOURCE_NAME \
  --dns-name firm-initiative-api
```

`--dns-name` must be globally unique within the region. Confirm:

```bash
az network public-ip show \
  --resource-group cdc_testing \
  --name PUBLIC_IP_RESOURCE_NAME \
  --query dnsSettings.fqdn -o tsv
```

Use that FQDN as `SERVER_NAME` in Nginx and Certbot. Do **not** use the VM's internal name (`*.internal.cloudapp.net`); it is not reachable on the public internet.

---

## 4. Register a custom domain (optional)

Azure DNS does not itself sell domain names. To buy one through Azure:

1. In the Azure Portal, open **App Services**.
2. Open **Domains** in the left menu.
3. Click **Add** and search for / register the name.

To host DNS for a domain you already own:

1. Search for **Azure DNS** in the portal.
2. Create a DNS zone.
3. Delegate the domain at your registrar to the Azure name servers shown on the zone.

Then point an A or CNAME record at the VM public IP / Azure FQDN and re-run Certbot with `-d your.domain`.

---

## 5. Containerized deployment (Docker, ACR, AKS)

Same resource group (`cdc_testing`). Example names: ACR `cdcfirminit`, AKS cluster `CDCFiApi`, images `fe-docker` (port 3000) and `be-docker` (port 8000).

### 1. Dockerfiles

**Frontend** (`fe-docker`):

```dockerfile
FROM node:14
WORKDIR /app
COPY package.json ./
RUN npm install
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "start"]
```

**Backend** (`be-docker`):

```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "main.py"]
```

Adjust the backend `CMD` if the app is started with Uvicorn (`uvicorn main:app --host 0.0.0.0 --port 8000`) instead of `python main.py`.

### 2. Install Docker on the build machine

```bash
sudo apt update
sudo apt install docker.io -y
sudo usermod -aG docker $USER
```

Log out and back in so the `docker` group applies. Official Azure CLI install (if needed on that machine): follow [Install the Azure CLI on Linux](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli-linux).

### 3. Build images

From each app directory:

```bash
docker build -t fe-docker .
docker build -t be-docker .
```

### 4. Create the AKS cluster

```bash
az aks create \
  --resource-group cdc_testing \
  --name CDCFiApi \
  --node-count 1 \
  --enable-addons monitoring \
  --generate-ssh-keys
```

Fetch kubeconfig:

```bash
az aks get-credentials \
  --resource-group cdc_testing \
  --name CDCFiApi
```

### 5. Create ACR and log in

```bash
az acr create \
  --resource-group cdc_testing \
  --name cdcfirminit \
  --sku Basic

az acr login -n cdcfirminit
```

`az acr login` is enough for Docker push. Avoid pasting `--expose-token` output into notes; tokens expire and are credentials.

### 6. Grant AcrPush if login/push fails

```bash
USER_ID=$(az ad signed-in-user show --query id -o tsv)
ACR_ID=$(az acr show --name cdcfirminit --query id -o tsv)

az role assignment create \
  --assignee "$USER_ID" \
  --scope "$ACR_ID" \
  --role AcrPush
```

Let AKS pull from this registry:

```bash
az aks update \
  --resource-group cdc_testing \
  --name CDCFiApi \
  --attach-acr cdcfirminit
```

### 7. Tag and push

```bash
docker tag fe-docker cdcfirminit.azurecr.io/fe-docker
docker tag be-docker cdcfirminit.azurecr.io/be-docker

docker push cdcfirminit.azurecr.io/fe-docker
docker push cdcfirminit.azurecr.io/be-docker
```

Use `sudo` only if your user is not in the `docker` group.

### 8. Kubernetes manifests

Image names must match what you pushed to ACR (not local tags like `my-frontend`).

**frontend-deployment.yaml**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: frontend
spec:
  replicas: 1
  selector:
    matchLabels:
      app: frontend
  template:
    metadata:
      labels:
        app: frontend
    spec:
      containers:
      - name: frontend
        image: cdcfirminit.azurecr.io/fe-docker
        ports:
        - containerPort: 3000
---
apiVersion: v1
kind: Service
metadata:
  name: frontend
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 3000
  selector:
    app: frontend
```

**backend-deployment.yaml**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: backend
spec:
  replicas: 1
  selector:
    matchLabels:
      app: backend
  template:
    metadata:
      labels:
        app: backend
    spec:
      containers:
      - name: backend
        image: cdcfirminit.azurecr.io/be-docker
        ports:
        - containerPort: 8000
---
apiVersion: v1
kind: Service
metadata:
  name: backend
spec:
  type: ClusterIP
  ports:
  - port: 8000
  selector:
    app: backend
```

### 9. Deploy and get the public endpoint

```bash
kubectl apply -f frontend-deployment.yaml
kubectl apply -f backend-deployment.yaml
kubectl get services
```

The frontend `LoadBalancer` service gets a public IP once Azure provisions it (`EXTERNAL-IP` on `kubectl get services`). Backend stays cluster-internal (`ClusterIP`) on port 8000.

### 10. Cluster autoscaler (optional)

```bash
az aks update \
  --resource-group cdc_testing \
  --name CDCFiApi \
  --enable-cluster-autoscaler \
  --min-count 1 \
  --max-count 3
```

---

## 6. Docker command cheat sheet

```bash
docker images
docker ps
docker ps -a
docker pull <image_name>
docker run <image_name>
docker stop <container_id>
docker start <container_id>
docker rm <container_id>
docker rmi <image_id>
docker build -t <image_name> .
docker push <image_name>
docker info
docker inspect <container_id_or_image_id>
docker logs <container_id>
docker exec -it <container_id> <command>
docker container prune
docker image prune
docker system prune
docker network ls
docker volume ls
```

Remove a specific ACR image tag locally (example):

```bash
docker rmi cdcdemocreg.azurecr.io/firm-initiative:v7
```
