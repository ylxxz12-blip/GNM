"""Export a neutral GNM v4 head for a frontal portrait refinement session."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def refinement_metadata(folder, image_size, keep, sigmas):
    """Bind the observations to this exact mesh, registration and photo."""
    result = dict(portrait_schema=2, image_size_px=np.asarray(image_size, dtype=np.int32))
    for key, name in [('head', 'head.obj'), ('portrait', 'portrait.png'),
                      ('parameters', 'parameters.npz')]:
        result[key + '_sha256'] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if sigmas is not None:
        # Decoder uncertainties may be isotropic or separate for x and y.
        sigma = np.asarray(sigmas[0], dtype=float)
        if sigma.shape not in ((len(keep), 1), (len(keep), 2)):
            raise ValueError('Unexpected GLR uncertainty dimensions')
        result['pixel_sigma'] = np.sqrt(np.mean(sigma[keep] ** 2, axis=1)).astype(np.float32)
    return result


def photo_rotation(neutral, posed):
    """Estimate a proper row-vector rotation without transferring expression."""
    a = neutral - neutral.mean(axis=0)
    b = posed - posed.mean(axis=0)
    u, scales, vt = np.linalg.svd(a.T @ b)
    if scales[1] < 1e-10:
        raise ValueError('Degenerate facial landmarks')
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


def lip_rim(faces, exterior, mouth):
    """Return the ordered exterior lip edge in compact skin vertex IDs.

    Use the winding of the triangles leading into the oral cavity. An open
    chain, branch or multiple cycles do not define a unique contact surface.
    """
    empty = np.empty(0, dtype=np.int64)
    border = faces[(exterior[faces].sum(1) == 2) & (mouth[faces].sum(1) == 1)]
    if len(border) < 3:
        return empty
    start = mouth[border].argmax(1)
    edges = border[np.arange(len(border))[:, None],
                   (start[:, None] + [1, 2]) % 3]
    following = dict(edges)
    if (len(following) != len(edges) or set(following) != set(following.values())
            or not exterior[edges].all()):
        return empty
    node = min(following)
    loop = []
    while node in following:
        loop.append(node)
        node = following.pop(node)
    return np.asarray(loop, dtype=np.int64) if not following else empty


def export_skin(model, identity, destination, prediction=None):
    """Orient by anatomical groups, keeping only referenced skin vertices."""
    vertices = model(identity=identity)
    faces = model.triangles_group('skin')
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError('Invalid GNM skin geometry')

    def center(*groups):
        points = vertices[model.vertex_group_mask(*groups)]
        if not len(points):
            raise ValueError(f'Missing GNM group {groups}')
        return points.mean(axis=0)

    def unit(vector):
        length = np.linalg.norm(vector)
        if length < 1e-8:
            raise ValueError('Degenerate head frame')
        return vector / length

    left = center('ears', '&left')
    right = center('ears', '&right')
    origin = (left + right) / 2
    # Subject left is viewer right. OBJ is Y up and faces +Z.
    x = unit(left - right)
    y = unit(np.cross(center('nose_region') - origin, x))
    z = np.cross(x, y)
    indices, mapping = np.unique(faces.ravel(), return_inverse=True)
    skin = (vertices[indices] - origin) @ np.stack([x, y, z], axis=1)
    rotation = np.eye(3)
    if prediction is not None:
        from gnm.shape import gnm_landmarks
        # The neutral head is upright. AHMR compares a frontal render to
        # the actual photograph, so keep the estimated camera orientation.
        config = gnm_landmarks.load_landmarks(
            gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
        anchors = np.unique(config.indices)
        posed = model(identity=identity, expression=prediction.expression[0],
                      rotations=prediction.rotations[0],
                      translation=prediction.translation[0])
        # GMR camera axes are X right, Y down, Z forward.
        canonical = vertices[anchors] @ np.stack([x, y, z], axis=1)
        rotation = photo_rotation(canonical, posed[anchors] * [1, -1, -1])
        skin = skin @ rotation
    with destination.open('x', encoding='ascii') as stream:
        stream.write('o Head\n')
        np.savetxt(stream, skin, fmt='v %.9f %.9f %.9f')
        stream.write('s 1\n')
        np.savetxt(stream, mapping.reshape(-1, 3) + 1, fmt='f %d %d %d')
    return rotation


def reconstruct(folder):
    if any((folder / name).exists() for name in
           ('head.obj', 'portrait.png', 'features.npz', 'parameters.npz')):
        raise FileExistsError('Use a new job directory for each portrait')
    with Image.open(folder / 'upload', formats=['JPEG', 'PNG']) as source:
        if source.width * source.height > 24_000_000 or getattr(source, 'is_animated', False):
            raise ValueError('Use one still photo up to 24 megapixels')
        photo = ImageOps.exif_transpose(source).convert('RGB')
        photo.thumbnail((2048, 2048))
        photo.save(folder / 'portrait.png')
        image = np.asarray(photo)

    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.prediction.predictors.core import camera
    from gnm.prediction.predictors.detectors import iterative_detector
    from gnm.shape import gnm_numpy

    args = dict(version=gnm_numpy.GNMMajorVersion.V4,
                variant=gnm_numpy.GNMVariant.HEAD)
    glr = landmarks.LandmarkModel.from_remote(
        **args, preset=catalog.LandmarkModelPreset.EDGE_XXS)
    boxes = iterative_detector.IterativeDetector(model=glr).predict_from_image(image)
    if len(boxes) != 1:
        raise ValueError('Expected exactly one face')
    predictor = gmr.GMRModel.from_remote(
        **args, signature='inference_with_camera_to_image')
    roi = predictor.roi_from_box(boxes[0])
    intrinsics = camera.PinholeIntrinsics.from_image_sizes([photo.size])
    prediction = predictor.predict_from_rois(
        [image], [roi], camera_to_image=intrinsics.crop([roi]))
    model = gnm_numpy.GNM.from_remote(**args)
    rotation = export_skin(model, prediction.identity[0], folder / 'head.obj', prediction)
    landmarks_2d = glr.predict_from_image(image, roi=glr.roi_from_box(boxes[0]))
    indices, compact = np.unique(model.triangles_group('skin'), return_inverse=True)
    mouth = model.vertex_group_mask('mouth_sock')[indices]
    exterior = model.vertex_group_mask('skin_exterior')[indices]
    ids = np.asarray(glr.decoder.metadata.landmark_indices)
    keep = np.isin(ids, indices)
    from gnm.shape import gnm_landmarks
    sparse = gnm_landmarks.load_landmarks(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
    if not np.isin(sparse.indices, indices).all():
        raise ValueError('Unexpected skin topology')
    # Retain eye observations separately from the visible skin constraints.
    eye_data = {}
    for side in ('right_eye', 'left_eye'):
        mask = model.vertex_group_mask(side)
        eye_data[side] = landmarks_2d.image_coordinates[0][mask[ids]]
    np.savez(folder / 'parameters.npz', identity=prediction.identity,
             expression=prediction.expression, rotations=prediction.rotations,
             translation=prediction.translation, photo_rotation=rotation)
    metadata = refinement_metadata(folder, photo.size, keep, landmarks_2d.image_sigmas)
    np.savez(folder / 'features.npz', **eye_data, **metadata,
             skin_uv=model.triangle_uvs_group('skin'),
             ears=model.vertex_group_mask('ears')[indices],
             sockets=model.vertex_group_mask('eye_sockets')[indices],
             mouth=mouth, lip_rim=lip_rim(compact.reshape(-1, 3), exterior, mouth),
             ids=np.searchsorted(indices, ids[keep]),
             pixels=landmarks_2d.image_coordinates[0][keep],
             sparse=np.searchsorted(indices, sparse.indices), weights=sparse.weights)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    reconstruct(parser.parse_args().folder)
