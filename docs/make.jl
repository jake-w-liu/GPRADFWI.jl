(VERSION.major, VERSION.minor) == (1, 13) ||
    error("documentation build requires Julia 1.13; found Julia $(VERSION)")

using Pkg

Pkg.activate(@__DIR__)
Pkg.instantiate()

using Documenter
using GPRADFWI

const package_root = dirname(@__DIR__)
const repository = "https://github.com/jake-w-liu/GPRADFWI.jl"

# README links are relative to the checkout. Resolve them against the same
# Git revision when rendering the standalone HTML manual.
in_checkout = ispath(joinpath(package_root,".git"))
commit = in_checkout ? readchomp(`git -C $package_root rev-parse HEAD`) : "main"
guide = read(joinpath(package_root,"README.md"),String)
function repository_link(link)
    path = link[3:end-1]
    kind = isdir(joinpath(package_root,path)) ? "tree" : "blob"
    return "]($repository/$kind/$commit/$path)"
end
guide = replace(guide,r"\]\(((?:examples|benchmarks|src|test|paper)(?:/[^)]+)?|LICENSE)\)" => repository_link)
guide = replace(guide,r"(?m)^```julia\r?$" => "```@example guide")
mktempdir() do source
    write(joinpath(source,"index.md"),guide)
    write(joinpath(source,"api.md"),"""
    # API reference

    ```@autodocs
    Modules = [GPRADFWI]
    Private = false
    ```
    """)
    makedocs(
        root = @__DIR__,
        source = source,
        build = joinpath(@__DIR__,"build"),
        sitename = "GPRADFWI.jl",
        modules = [GPRADFWI],
        # A local clone can have a filesystem path for its origin.
        remotes = in_checkout ? Dict(package_root => (Documenter.Remotes.GitHub("jake-w-liu", "GPRADFWI.jl"), commit)) : nothing,
        checkdocs = :exports,
        warnonly = false,
        doctest = true,
        format = Documenter.HTML(prettyurls = get(ENV,"CI","false") == "true",
                                 edit_link = nothing,repolink = repository),
        pages = ["User guide" => "index.md", "API reference" => "api.md"],
    )
end

if get(ENV, "CI", "false") == "true" && get(ENV,"DOCUMENTER_DEPLOY","true") == "true"
    deploydocs(
        repo = "github.com/jake-w-liu/GPRADFWI.jl.git",
    )
end
