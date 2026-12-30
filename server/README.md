# ClipSnipe server

An optional server that you run yourself. It does two things:

- **Accounts:** keeps your collections, examples and settings the same on all your devices.
- **Checking images:** runs the CLIP model for devices that are too slow, such as phones. Each device has its own switch for this, which is off at first.

## What you need

- A Linux machine with [Docker](https://docs.docker.com/engine/install/), 2 CPU cores, 1 GB of free memory and 5 GB of free disk space. No GPU is needed.
- An address with HTTPS that your devices can reach. The extension refuses plain `http://`, except for `localhost`.

## Setting it up

```bash
git clone https://github.com/voxelith/clipsnipe-extension.git
```

```bash
cd clipsnipe-extension/server && cp .env.example .env
```

Set `INVITE_CODE` in `.env` to the output of this command. It is needed to create an account, so that strangers can't.

```bash
openssl rand -hex 12
```

Then choose how the server gets HTTPS. The first start takes a few minutes, because it downloads the model.

**If the machine already has a reverse proxy**, such as Caddy, nginx or Traefik, let it forward to `127.0.0.1:8080`. It must accept requests of 2 MB (nginx: `client_max_body_size 2m;`). Change `PORT` in `.env` if 8080 is taken.

```bash
docker compose up -d --build
```

**If it doesn't**, use the included Caddy, which gets a certificate by itself. Point a domain at the machine, set `DOMAIN` in `.env`, and open ports 80 and 443.

```bash
docker compose --profile https up -d --build
```

In the extension, open **Account and settings**, press **Create an account**, and enter the address, a name, a password and the invite code. On your other devices, sign in with the same name and password.

## Looking after it

List accounts:

```bash
docker compose exec clip node accounts.mjs list
```

Set a new password if you forgot yours. This signs every device out:

```bash
docker compose exec clip node accounts.mjs reset-password NAME
```

Delete an account and everything it synced. Devices keep their own copies:

```bash
docker compose exec clip node accounts.mjs delete NAME
```

Accounts are in the `data` volume, which `docker compose down -v` deletes. To update, run `git pull` and start it again.

## What it can see

Synced collections are stored as they are, including small copies of the images you picked, so anyone who controls the machine can see them. Passwords and device tokens are only stored as hashes. Images sent to be checked are not stored or logged.
