import flask
import requests

import auth

bp = flask.Blueprint("streaming", __name__)


@bp.route("/<path:path>/whep", methods=["GET", "POST", "OPTIONS"])
@auth.require_permission("dashboard:view")
def proxy_whep(path):
    """
    Proxy WHEP signaling requests to the local MediaMTX instance.
    ---
    tags:
      - Streaming
    parameters:
      - name: path
        in: path
        type: string
        required: true
        description: Stream path forwarded to the upstream `/<path>/whep` endpoint.
    responses:
      200:
        description: Successful proxied WHEP response.
      201:
        description: Successful proxied WHEP response created by the upstream service.
      204:
        description: Successful proxied WHEP response without content.
      401:
        description: Missing or invalid access token.
      403:
        description: Authenticated user lacks permission to view the dashboard stream.
    """
    # Proxy WHEP requests to the local mediamtx server
    target_url = "http://127.0.0.1:8889/%s/whep" % path
    headers = {k: v for k, v in flask.request.headers.items() if k.lower() != "host"}

    if flask.request.method == "OPTIONS":
        resp = requests.options(target_url, headers=headers)
    elif flask.request.method == "POST":
        resp = requests.post(target_url, data=flask.request.data, headers=headers)
    else:
        resp = requests.get(target_url, headers=headers)

    excluded_headers = {"content-encoding", "content-length", "transfer-encoding", "connection"}
    response_headers = [(name, value) for (name, value) in resp.raw.headers.items() if name.lower() not in excluded_headers]
    return flask.Response(resp.content, resp.status_code, response_headers)
