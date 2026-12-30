# ClipSnipe server

Runs the CLIP model for devices that are too slow to do it themselves, such as phones. It is optional: by default the extension runs the model on the device.

The device shrinks each new image to 224×224 pixels and sends that. The server answers with 512 numbers. Matching, collections and the cache stay on the device. The server does not store or log images, words or addresses, but whoever controls it could see them.

## What to rent

- A small Linux server with 2 CPU cores and 2 GB of memory. No GPU is needed: two cores handle about 30 images per second.
- About 5 GB of free disk space.
- A domain name, or a subdomain, that points at the server's IP address. HTTPS needs it.
- Ports 80 and 443 open.

A location near you keeps the wait short.

## Setting it up

Install [Docker](https://docs.docker.com/engine/install/) on the server, copy this folder to it, and in the folder:

```bash
cp .env.example .env
```

Set `DOMAIN` in `.env`, and set `PASSWORD` to the output of:

```bash
openssl rand -hex 24
```

Then start it. The first time takes a few minutes, because it downloads the model.

```bash
docker compose up -d --build
```

Caddy gets the HTTPS certificate by itself. In the extension, open **Settings and backup**, enter the address and password under **Use my server**, and press **Connect**.

To change the password, edit `.env` and run the last command again.

## Without Docker

With Node 22 or later, `npm install` and `PASSWORD=… npm start` listen on port 8080. Set `HOST=127.0.0.1` to accept only this computer. The extension allows plain `http://` only for `localhost`, so anything else needs an HTTPS proxy in front.
