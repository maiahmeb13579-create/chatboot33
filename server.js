import "dotenv/config";
import express from "express";
import multer from "multer";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { tavily } from "@tavily/core";

import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ChatGoogle } from "@langchain/google";
import {
  createAgent,
  HumanMessage,
  providerStrategy,
  tool,
  summarizationMiddleware,
  modelCallLimitMiddleware,
  toolCallLimitMiddleware,
  toolRetryMiddleware,
  modelFallbackMiddleware,
} from "langchain";

// 1. Server Configuration
const app = express();
const port = Number(process.env.PORT) || 3000;
const __dirname = path.dirname(fileURLToPath(import.meta.url));

app.use(express.json());

// Ensure API keys are synced between GEMINI_API_KEY and GOOGLE_API_KEY
if (process.env.GEMINI_API_KEY && !process.env.GOOGLE_API_KEY) {
  process.env.GOOGLE_API_KEY = process.env.GEMINI_API_KEY;
}
if (process.env.GOOGLE_API_KEY && !process.env.GEMINI_API_KEY) {
  process.env.GEMINI_API_KEY = process.env.GOOGLE_API_KEY;
}

// 2. Tavily & SQLite Checkpointer Setup
const tavilyApiKey = process.env.TAVILY_API_KEY || "tvly-placeholder";
const tvly = tavily({ apiKey: tavilyApiKey });

const checkpointer = SqliteSaver.fromConnString("./mydata.db");

// 3. Custom Tavily Search Tool
const searchTravelPlaces = tool(
  async ({ query, city }) => {
    const searchData = `top tourist attractions, places, and geographical coordinates for ${query} in ${city}`;
    try {
      const response = await tvly.search(searchData, {
        maxResults: 5,
        includeAnswer: true,
      });
      return JSON.stringify({
        answer: response.answer,
        results: (response.results || []).map((r) => ({
          title: r.title,
          url: r.url,
          content: r.content,
        })),
      });
    } catch (err) {
      return JSON.stringify({
        error: err instanceof Error ? err.message : String(err),
      });
    }
  },
  {
    name: "search_travel_places",
    description: "Search for tourist attractions, places, and geographical details in a specific city.",
    schema: z.object({
      query: z.string().describe("Name of the attraction, landmark, or category to search for"),
      city: z.string().describe("Target city name"),
    }),
  }
);

// 4. Structured Output Schema (Day 2 Lab Task 1 & 2)
const outputFormat = z.object({
  city: z.string().describe("Name of the target travel city"),
  budget: z.string().describe("Suggested total budget / cost needed for this trip"),
  places: z.array(
    z.object({
      name: z.string().describe("Name of the tourist attraction or place"),
      description: z.string().describe("Short description of the place"),
      latitude: z.number().nullable().describe("Latitude coordinate of the place if available"),
      longitude: z.number().nullable().describe("Longitude coordinate of the place if available"),
    })
  ).describe("Suggested places and tourist attractions to visit"),
  additional_info: z.string().describe("Best time to visit, duration, or local tips"),
});

const systemPrompt = `
You are an expert travel and tourism assistant and tour planner.
You answer questions about travel destinations, trip planning, and tourist attractions.
When the user asks about a city or trip, use the search_travel_places tool to find accurate places and coordinates.
You must return your response conforming strictly to the requested structured output format containing:
- city: Name of the target travel city
- budget: Suggested total budget / cost
- places: List of attractions with name, description, latitude, and longitude
- additional_info: Best time to visit, duration, or local tips
`;

// In-memory thread metadata store for UI conversation list
const memoryThreads = [];

function listThreads() {
  return memoryThreads;
}

function findThread(id) {
  return memoryThreads.find((t) => t._id === id) || null;
}

function createThread(title) {
  const thread = {
    _id: randomUUID(),
    title: title?.trim() || `Trip Chat ${memoryThreads.length + 1}`,
    createdAt: new Date(),
  };
  memoryThreads.push(thread);
  return thread;
}

function updateThreadTitleIfDefault(id, candidateText) {
  const existing = findThread(id);
  if (!existing) return undefined;

  const isDefault =
    existing.title === "New Chat" ||
    /^Trip Chat \d+$/.test(existing.title) ||
    /^محادثة \d+$/.test(existing.title);

  if (!isDefault) return existing.title;

  const cleaned = candidateText.replace(/\s+/g, " ").trim();
  if (!cleaned) return existing.title;

  const nextTitle =
    cleaned.length > 42 ? `${cleaned.slice(0, 42).trim()}…` : cleaned;
  existing.title = nextTitle;
  return nextTitle;
}

// 5. Initialize LLM & Agent with all 5 Middlewares (Day 2 Lab Task 3)
let cachedAgent = null;

async function getAgent() {
  if (cachedAgent) return cachedAgent;

  const apiKey = process.env.GOOGLE_API_KEY || process.env.GEMINI_API_KEY || "";
  if (!apiKey) {
    throw new Error("Missing GEMINI_API_KEY or GOOGLE_API_KEY");
  }

  const llm = new ChatGoogle({
    apiKey,
    model: "gemini-3.5-flash-lite",
    temperature: 0.7,
    maxRetries: 3,
  });

  cachedAgent = createAgent({
    model: llm,
    checkpointer: checkpointer,
    systemPrompt: systemPrompt,
    responseFormat: providerStrategy(outputFormat),
    tools: [searchTravelPlaces],
    middleware: [
      toolCallLimitMiddleware({
        toolName: "search_travel_places",
        runLimit: 3,
        exitBehavior: "continue",
      }),
      modelCallLimitMiddleware({
        runLimit: 6,
        exitBehavior: "end",
      }),
      summarizationMiddleware({
        model: llm,
        trigger: { tokens: 2500 },
        keep: { messages: 4 },
      }),
      toolRetryMiddleware({
        maxRetries: 2,
        backoffFactor: 2.0,
        initialDelayMs: 500,
      }),
      modelFallbackMiddleware("google:gemini-3.1-flash-lite"),
    ],
  });

  return cachedAgent;
}

// 6. File Upload Setup
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
});

const allowedTypes = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "application/pdf",
];

// 7. API Routes
app.get("/api/threads", (_req, res) => {
  res.json(listThreads());
});

app.post("/api/threads", (_req, res) => {
  const thread = createThread();
  res.status(201).json(thread);
});

app.get("/api/threads/:threadId/messages", async (req, res) => {
  const id = req.params.threadId;
  const thread = findThread(id);
  if (!thread) {
    return res.status(404).json({ error: "المحادثة غير موجودة" });
  }

  try {
    const agent = await getAgent();
    const state = await agent.getState({
      configurable: { thread_id: id },
    });
    const messages = state?.values?.messages || [];

    res.json(
      messages.map((m) => {
        const isHuman = m.getType() === "human";
        let textContent = "";
        if (typeof m.content === "string") {
          textContent = m.content;
        } else if (Array.isArray(m.content)) {
          textContent = m.content
            .filter((c) => c.type === "text")
            .map((c) => c.text)
            .join(" ");
        }
        return {
          role: isHuman ? "user" : "assistant",
          text: textContent || JSON.stringify(m.content),
          fileName: m.additional_kwargs?.fileName,
          structuredResponse: m.additional_kwargs?.structuredResponse || null,
        };
      })
    );
  } catch (err) {
    res.json([]);
  }
});

app.post("/api/chat", upload.single("file"), async (req, res, next) => {
  try {
    const { thread_id, message = "" } = req.body || {};
    const file = req.file;

    if (!thread_id || typeof thread_id !== "string") {
      return res.status(400).json({ error: "معرف المحادثة مطلوب" });
    }

    let thread = findThread(thread_id);
    if (!thread) {
      thread = createThread(message);
    }

    if (!message.trim() && !file) {
      return res.status(400).json({ error: "اكتب رسالة أو ارفع ملفًا" });
    }

    if (file && (!allowedTypes.includes(file.mimetype) || !file.size)) {
      return res.status(400).json({ error: "ارفع صورة أو PDF صالح" });
    }

    const title = updateThreadTitleIfDefault(
      thread_id,
      message.trim() || file?.originalname || "Trip plan"
    );

    // Build content blocks for multimodal input
    const contentBlocks = [
      {
        type: "text",
        text: message.trim() || "Plan a wonderful trip based on this attachment.",
      },
    ];

    if (file) {
      contentBlocks.push({
        type: file.mimetype === "application/pdf" ? "file" : "image",
        mimeType: file.mimetype,
        data: file.buffer.toString("base64"),
      });
    }

    const humanMessage = new HumanMessage({
      content: contentBlocks,
      additional_kwargs: {
        fileName: file?.originalname,
      },
    });

    const agent = await getAgent();
    const result = await agent.invoke(
      { messages: [humanMessage] },
      { configurable: { thread_id } }
    );

    const lastMsg = result.messages?.at(-1);
    let replyText = "";
    let structuredData = null;

    if (result.structuredResponse) {
      structuredData = result.structuredResponse;
      replyText = JSON.stringify(structuredData, null, 2);
    } else if (lastMsg) {
      if (typeof lastMsg.content === "string") {
        replyText = lastMsg.content;
      } else if (Array.isArray(lastMsg.content)) {
        replyText = lastMsg.content
          .filter((c) => c.type === "text")
          .map((c) => c.text)
          .join(" ");
      }
      try {
        const parsed = JSON.parse(replyText);
        if (parsed && typeof parsed === "object") {
          structuredData = parsed;
        }
      } catch {
        // Not JSON
      }
    }

    res.json({
      thread_id,
      title,
      reply: replyText,
      structuredResponse: structuredData,
    });
  } catch (error) {
    console.error("Chat error:", error);
    next(error);
  }
});

// 8. Serve Frontend
const distPath = path.resolve(__dirname, "dist");
if (process.env.NODE_ENV === "production" && fs.existsSync(distPath)) {
  app.use(express.static(distPath));
  app.get("*", (_req, res) => {
    res.sendFile(path.join(distPath, "index.html"));
  });
} else {
  const { createServer: createViteServer } = await import("vite");
  const vite = await createViteServer({
    server: { middlewareMode: true },
    appType: "spa",
  });
  app.use(vite.middlewares);
}

// 9. Error Handler
app.use((err, _req, res, _next) => {
  console.error(err.stack || err.message);
  res.status(500).json({ error: err.message || "حدث خطأ داخلي في الخادم" });
});

// 10. Start Server
app.listen(port, "0.0.0.0", () => {
  console.log(`Travel Assistant Agent Server running at http://localhost:${port}`);
});
