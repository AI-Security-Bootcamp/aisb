// One WebSocket to the backend. The server owns all state; this class only
// sends operations and hands incoming events to a listener.

type Listener = (event: any) => void;

export class Connection {
  private socket: WebSocket | null = null;
  private nextRequest = 1;
  private pending = new Map<number, (reply: any) => void>();
  private queue: string[] = [];

  constructor(
    private onEvent: Listener,
    private onStatus: (connected: boolean) => void,
  ) {
    this.connect();
  }

  private connect() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${scheme}://${location.host}/ws`);
    this.socket = socket;
    socket.onopen = () => {
      this.onStatus(true);
      this.queue.splice(0).forEach((message) => socket.send(message));
    };
    socket.onmessage = (message) => {
      const event = JSON.parse(message.data);
      if (event.type === "reply") {
        this.pending.get(event.req)?.(event);
        this.pending.delete(event.req);
      } else {
        this.onEvent(event);
      }
    };
    socket.onclose = () => {
      this.onStatus(false);
      // The backend may be restarting; keep trying. It resends the full state on connect.
      setTimeout(() => this.connect(), 1000);
    };
  }

  /** Fire-and-forget operation, e.g. `send("run", { ids: ["c03"] })`. */
  send(op: string, payload: object = {}) {
    const message = JSON.stringify({ op, ...payload });
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(message);
    else this.queue.push(message);
  }

  /** Operation with a reply, e.g. completions. */
  request<T = any>(op: string, payload: object = {}): Promise<T> {
    const req = this.nextRequest++;
    return new Promise((resolve) => {
      this.pending.set(req, resolve);
      this.send(op, { ...payload, req });
    });
  }
}
