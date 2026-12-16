# Provenance of the tables that the examples and the scripts of the article write:
# the versions of Julia, Enzyme and the package, the commit of the package checkout,
# the processor and, with `threads=true`, the thread pools of the process, in the
# form that the generator of the article reads. The commit is read once, when this
# file is included, so that a commit made during a long run does not change the
# record; "-dirty" marks uncommitted changes. A copy that is not a git repository,
# such as the output of `git archive`, names its commit in GPR_PACKAGE_COMMIT.
using GPRADFWI
if !@isdefined(PACKAGE_COMMIT)
    const PACKAGE_COMMIT = let dir = pkgdir(GPRADFWI)
        git(args...) = try
            readchomp(pipeline(`git -C $dir $args`; stderr=devnull))
        catch
            ""
        end
        # Only a checkout whose own top is the package folder names the commit: a copy
        # inside another work tree would otherwise report the commit of that repository.
        canonical(path) = (p = normpath(realpath(path)); Sys.iswindows() ? lowercase(p) : p)
        top = git("rev-parse", "--show-toplevel")
        own = !isempty(top) && ispath(top) && canonical(top) == canonical(dir)
        commit = own ? git("describe", "--always", "--dirty", "--abbrev=7") : ""
        isempty(commit) ? get(ENV, "GPR_PACKAGE_COMMIT", "unknown") : commit
    end
    package_commit() = PACKAGE_COMMIT
    provenance(; threads::Bool=true) =
        "Julia $VERSION, Enzyme $(pkgversion(GPRADFWI.Enzyme)), GPRADFWI $(pkgversion(GPRADFWI)) " *
        "($(package_commit())), $(Sys.cpu_info()[1].model)" *
        (threads ? ", threads=$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))" : "")
end
