{
  lib,
  python3Packages,
  ffmpeg-headless,
  makeWrapper,
  ariblib-src,
  silero-vad-src,
}:

let
  ariblib = python3Packages.buildPythonPackage {
    pname = "ariblib";
    version = "0.2.0-unstable-2026-04-01";
    pyproject = true;
    src = ariblib-src;

    build-system = [
      python3Packages.setuptools
    ];

    # ariblib ships without an automated test suite requiring TS fixtures
    doCheck = false;

    pythonImportsCheck = [ "ariblib" ];

    meta = with lib; {
      description = "Python implementation of ARIB STD-B10 and ARIB STD-B24 (tsukumijima fork)";
      homepage = "https://github.com/tsukumijima/ariblib";
      license = licenses.mit;
    };
  };
in
python3Packages.buildPythonApplication {
  pname = "tsugiki";
  version = "0.1.0";
  pyproject = true;

  src = lib.cleanSourceWith {
    src = ../.;
    filter =
      path: type:
      let
        baseName = baseNameOf (toString path);
      in
      !(lib.elem baseName [
        ".testdata"
        ".venv"
        ".git"
        "result"
        ".pytest_cache"
        ".ruff_cache"
      ]);
  };

  build-system = [
    python3Packages.hatchling
  ];

  # Replace direct git URL dependency on ariblib with standard package requirement
  # since ariblib is provided from nixpkgs / flake input.
  postPatch = ''
    substituteInPlace pyproject.toml \
      --replace-fail 'ariblib @ git+https://github.com/tsukumijima/ariblib.git' 'ariblib'
  '';

  dependencies = with python3Packages; [
    ariblib
    httpx
    numpy
    onnxruntime
    rich
    scipy
    typer
  ];

  nativeBuildInputs = [
    makeWrapper
  ];

  nativeCheckInputs = with python3Packages; [
    pytestCheckHook
  ];

  preCheck = ''
    export HOME="$TMPDIR"
  '';

  makeWrapperArgs = [
    "--prefix"
    "PATH"
    ":"
    (lib.makeBinPath [ ffmpeg-headless ])
    "--set-default"
    "TSUGIKI_SILERO_VAD_MODEL"
    "${silero-vad-src}/src/silero_vad/data/silero_vad.onnx"
  ];

  pythonImportsCheck = [ "tsugiki" ];

  meta = with lib; {
    description = "Extract ARIB captions from one MPEG-TS recording, synchronize by audio, and inject into another ARIB TS for KonomiTV";
    license = licenses.mit;
    mainProgram = "tsugiki";
  };
}
