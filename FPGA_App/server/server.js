const http = require('http');

let isFalling = false;
let nextEventId = 1;
let currentEvent = null;

function statusPayload() {
  return {
    isFalling,
    eventId: currentEvent ? currentEvent.eventId : null,
    triggeredAt: currentEvent ? currentEvent.triggeredAt : null,
  };
}

const server = http.createServer((request, response) => {
  response.setHeader('Access-Control-Allow-Origin', '*');
  response.setHeader('Content-Type', 'application/json');

  if (request.method === 'GET' && request.url === '/status') {
    response.end(JSON.stringify(statusPayload()));
    return;
  }

  if (request.method === 'POST' && request.url === '/simulate-fall') {
    // Consume the POST body before responding. This makes the endpoint
    // reliable for Python urllib clients on Windows and for mobile clients.
    request.on('data', () => {});

    request.on('end', () => {
      const eventId = nextEventId++;
      const triggeredAt = Date.now();
      currentEvent = { eventId, triggeredAt };
      isFalling = true;

      response.end(JSON.stringify({
        success: true,
        signal: 'is_falling',
        eventId,
        triggeredAt,
      }));

      setTimeout(() => {
        if (currentEvent && currentEvent.eventId === eventId) {
          isFalling = false;
        }
      }, 5000);
    });

    return;
  }

  response.statusCode = 404;
  response.end(JSON.stringify({ error: 'Not found' }));
});

const port = Number(process.env.PORT || 50222);

server.listen(port, '0.0.0.0', () => {
  console.log(`Fall signal server running on port ${port}`);
});
