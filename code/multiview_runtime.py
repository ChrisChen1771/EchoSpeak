import json
from multiview import predict_arrays

def load(folder):
    recipe=json.loads((folder/'multiview.json').read_text())
    return lambda image,direction,model,ka,kr: predict_arrays(image,direction,model,recipe,identity=(ka,kr))
