FROM node:22-slim
WORKDIR /app
ENV NODE_ENV=production MODEL_CACHE=/app/models
COPY package.json ./
RUN npm install --omit=dev --no-audit --no-fund
COPY app.mjs model.mjs main.mjs ./
# Downloads about 420 MB, so that the server starts without the internet.
RUN node main.mjs --download
USER node
EXPOSE 8080
CMD ["node", "main.mjs"]
