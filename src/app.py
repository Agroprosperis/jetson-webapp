import auth
import cookies
import flask
import logging
import storage
import tokens

from flasgger import Swagger
from routes import accounts, pages
from routes import models as model_routes
from routes import pipeline as pipeline_routes
from routes import results as result_routes
from routes import settings as settings_routes
from routes import stage as stage_routes
from routes import streaming as streaming_routes
from werkzeug.middleware.proxy_fix import ProxyFix

app = flask.Flask(__name__, template_folder=".")

# --- SWAGGER CONFIGURATION ---
app.config['SWAGGER'] = {
    'title': 'Desktop Inference Pipeline API',
    'uiversion': 3,
    'specs_route': '/api/docs/'  # The URL where Swagger UI will be available
}

# Caddy terminates TLS on :9443 and forwards X-Forwarded-Proto.
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1)

# Initialize Flasgger
swagger = Swagger(app, decorators=[auth.require_permission("swagger:view", html_redirect=True)])
storage.init_storage()

app.register_blueprint(accounts.bp)
app.register_blueprint(pages.bp)
app.register_blueprint(settings_routes.bp)
app.register_blueprint(model_routes.bp)
app.register_blueprint(result_routes.bp)
app.register_blueprint(stage_routes.bp)
app.register_blueprint(pipeline_routes.bp)
app.register_blueprint(streaming_routes.bp)


@app.after_request
def apply_pending_auth_cookies(response):
    if getattr(flask.g, "_skip_auth_cookie_refresh", False):
        return response

    pending = getattr(flask.g, "_auth_cookie_refresh", None)
    if pending is None:
        return response

    return cookies.set_auth_cookies(
        response,
        pending["access_token"],
        pending["refresh_token"],
        access_max_age=tokens.ACCESS_TOKEN_TTL_SECONDS,
        refresh_max_age=tokens.REFRESH_TOKEN_TTL_SECONDS,
    )


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    app.run(host="0.0.0.0", port=8000, threaded=True)
