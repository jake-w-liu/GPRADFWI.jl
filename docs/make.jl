using Pkg

Pkg.activate(@__DIR__)
Pkg.develop(PackageSpec(path=joinpath(@__DIR__, "..")))
Pkg.instantiate()

using Documenter
using GPRADFWI

makedocs(
    sitename = "GPRADFWI.jl",
    modules = [GPRADFWI],
    checkdocs = :exports,
    warnonly = false,
    doctest = true,
    format = Documenter.HTML(prettyurls = get(ENV, "CI", "false") == "true"),
    pages = [
        "Home" => "index.md",
        "Getting started" => "getting-started.md",
        "Advanced use" => "advanced.md",
        "User guide" => "user-guide.md",
        "Examples" => "examples.md",
        "API" => "api.md",
    ],
)

if get(ENV, "CI", "false") == "true"
    deploydocs(
        repo = "github.com/jake-w-liu/GPRADFWI.jl.git",
    )
end
