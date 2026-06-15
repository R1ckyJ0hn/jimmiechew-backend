import os
import replicate
from pathlib import Path
from flask import Flask, send_file, jsonify
from flask_restx import Api, Resource, fields
from werkzeug.exceptions import HTTPException

app = Flask(__name__)

api = Api(
    app,
    version="1.0",
    title="Imagen 4 Image Generator",
    description="Generate images from a text prompt using Google Imagen 4 via Replicate.",
    doc="/docs",
)

ns = api.namespace("generate", description="Image generation operations")

prompt_model = api.model(
    "PromptInput",
    {
        "prompt": fields.String(
            required=True,
            description="Text description of the image to generate",
            example="A hyperrealistic scenic view of an ocean from an expensive black hotel room",
        )
    },
)

REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN")

print("\n\n ",REPLICATE_API_TOKEN)

OUTPUT_DIR = Path("storage/generated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@ns.route("/image")
class GenerateImage(Resource):
    @ns.expect(prompt_model, validate=True)
    @ns.response(200, "Image generated and returned as JPEG")
    @ns.response(400, "Missing or invalid prompt")
    @ns.response(500, "Generation failed")
    def post(self):
        """Generate an image from a text prompt and return the JPEG file."""
        payload = api.payload
        prompt = (payload or {}).get("prompt", "").strip()
        if not prompt:
            api.abort(400, "prompt must be a non-empty string")

        client = replicate.Client(api_token=REPLICATE_API_TOKEN)

        output = client.run(
            "google/imagen-4",
            input={
                "prompt": prompt,
                "image_size": "1K",
                "aspect_ratio": "3:4",
                "output_format": "jpg",
                "safety_filter_level": "block_medium_and_above",
            },
        )

        file_path = OUTPUT_DIR / "imagen_output.jpg"
        with open(file_path, "wb") as f:
            f.write(output.read())

        return send_file(file_path, mimetype="image/jpeg", as_attachment=False)


@app.errorhandler(HTTPException)
def handle_http(e):
    return jsonify({"error": e.description}), e.code


if __name__ == "__main__":
    app.run(debug=True, port=5000)
