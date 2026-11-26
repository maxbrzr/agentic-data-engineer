/**
 * ade-tools: exposes the MCP validation server's tools to Pi.
 *
 * Pi has no built-in MCP support (by design), so this extension lists the
 * server's tools at startup and registers each one as a Pi tool that forwards
 * calls via JSON-RPC (stateless Streamable HTTP). OpenCode reaches the same
 * server natively as `ade-tools_<tool>`; here the tools keep their own names.
 * If the server is unreachable, no tools are registered (like OpenCode's
 * "failed" MCP state) and the host still re-runs every check after the agent.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const MCP_URL = process.env.ADE_MCP_URL ?? "http://mcp-server:8000/mcp";
let nextId = 0;

async function rpc(method: string, params: unknown, signal?: AbortSignal): Promise<any> {
  const response = await fetch(MCP_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
    body: JSON.stringify({ jsonrpc: "2.0", id: ++nextId, method, params }),
    signal,
  });
  const body = await response.text();
  const type = response.headers.get("content-type") ?? "";
  let message: any;
  if (type.includes("text/event-stream")) {
    const data = body.split("\n").filter((line) => line.startsWith("data:"));
    if (data.length === 0) throw new Error(`empty event stream (HTTP ${response.status})`);
    message = JSON.parse(data[data.length - 1].slice(5).trim());
  } else {
    message = JSON.parse(body);
  }
  if (message.error) throw new Error(message.error.message ?? JSON.stringify(message.error));
  return message.result;
}

export default async function (pi: ExtensionAPI) {
  let tools: Array<{ name: string; description?: string; inputSchema: unknown }>;
  try {
    tools = (await rpc("tools/list", {})).tools ?? [];
  } catch (error) {
    console.error(`[ade-tools] MCP server unreachable at ${MCP_URL}: ${error}`);
    return;
  }
  for (const tool of tools) {
    pi.registerTool({
      name: tool.name,
      label: tool.name,
      description: tool.description ?? tool.name,
      parameters: Type.Unsafe(tool.inputSchema as any),
      async execute(_toolCallId, params, signal) {
        const result = await rpc("tools/call", { name: tool.name, arguments: params }, signal);
        const text = (result.content ?? [])
          .map((item: any) => item.text ?? "")
          .join("\n");
        if (result.isError) throw new Error(text || `${tool.name} failed`);
        return { content: [{ type: "text", text }], details: result.structuredContent ?? {} };
      },
    });
  }
}
