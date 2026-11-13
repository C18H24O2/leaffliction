{
  description = "Leaffliction";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixpkgs-unstable";
  };

  outputs =
    { self, nixpkgs, ... }@inputs:
    let
      inherit (self) outputs;

      forAllSystems =
        function:
        nixpkgs.lib.genAttrs nixpkgs.lib.systems.flakeExposed (
          system: function nixpkgs.legacyPackages.${system}
        );
    in
    {
      formatter = forAllSystems (pkgs: pkgs.nixfmt);
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          nativeBuildInputs = with pkgs; [
            (python314.withPackages (p: with p; [
              setuptools
              wheel
              virtualenv
              uv

              matplotlib
              pandas
              numpy
              tqdm
              #plantcv
              scikit-learn
              torch
              torchvision
              opencv-python
            ]))
          ];
        };
      });
    };
}
