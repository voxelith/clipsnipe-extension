FROM node:22-slim
WORKDIR /app
ENV NODE_ENV=production NODE_OPTIONS=--disable-warning=ExperimentalWarning MODEL_CACHE=/app/models DATA=/data
COPY package.json ./
RUN npm install --omit=dev --no-audit --no-fund
# Downloads about 420 MB, so that the server starts without the internet.
COPY model.mjs download.mjs ./
RUN node download.mjs
COPY *.mjs ./
RUN mkdir /data && chown node /data
VOLUME /data
USER node
EXPOSE 8080
CMD ["node", "main.mjs"]
