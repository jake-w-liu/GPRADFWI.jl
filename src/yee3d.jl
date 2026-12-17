"""
    YeeGrid3D(nx, ny, nz; spacing, dt=nothing, npml=0, order=3,
              reflection=1e-6, kappa_max=3, alpha_max=0)

Rectangular 3D Yee grid with PEC outer faces at coordinates zero and
`(n-1)*spacing`. Supply spacings in metres, as a scalar or an x/y/z triple.
`npml` gives the number of absorbing cells on each face, as a scalar or one
width per axis. A zero width disables the corresponding pair of layers.
The CPML uses polynomial grading, a target normal-incidence reflection, and
`alpha_max` in S/m. The default time step is 95% of the vacuum 3D CFL limit.
Every simulation checks the CFL limit of its actual material.
"""
struct YeeGrid3D
    nx::Int
    ny::Int
    nz::Int
    spacing::NTuple{3,Float64}
    dt::Float64
    npml::NTuple{3,Int}
    order::Int
    reflection::Float64
    kappa_max::Float64
    alpha_max::Float64
    function YeeGrid3D(nx::Integer,ny::Integer,nz::Integer; spacing,dt=nothing,npml=0,
                       order::Integer=3,reflection::Real=1e-6,kappa_max::Real=3,
                       alpha_max::Real=0)
        dims = (Int(nx),Int(ny),Int(nz))
        all(>=(3),dims) || throw(ArgumentError("each Yee axis needs at least three nodes"))
        Base.checked_mul(Base.checked_mul(dims[1],dims[2]),dims[3])
        h = _yee3_triple(spacing,Float64)
        all(x -> isfinite(x) && x > 0,h) || throw(ArgumentError("spacings must be finite and positive"))
        p = _yee3_triple(npml,Int)
        all(a -> 0 <= p[a] <= (dims[a]-1)÷2,1:3) || throw(ArgumentError("invalid 3D CPML widths"))
        target,kappa,alpha = Float64(reflection),Float64(kappa_max),Float64(alpha_max)
        order >= 1 && 0 < target < 1 && isfinite(kappa) && kappa_max >= 1 &&
            isfinite(alpha) && alpha_max >= 0 ||
            throw(ArgumentError("invalid 3D CPML grading"))
        step = isnothing(dt) ? 0.95 * sqrt(eps0*mu0)/hypot(inv.(h)...) : Float64(dt)
        isfinite(step) && step > 0 || throw(ArgumentError("dt must be finite and positive"))
        new(dims...,h,step,p,Int(order),target,kappa,alpha)
    end
end

function _yee3_triple(x,::Type{T}) where T
    v = x isa Real ? (x,x,x) : x
    length(v) == 3 || throw(ArgumentError("supply one value or three axis values"))
    return ntuple(i -> T(v[i]),3)
end

Base.size(g::YeeGrid3D) = (g.nx,g.ny,g.nz)

_yee3_map(x::Real) = Float64(x)
function _yee3_map(x::AbstractArray{T,3}) where T
    T <: Real || all(v -> v isa Real, x) || throw(ArgumentError("material maps require real values"))
    return Array{Float64,3}(x)
end
_yee3_map(x::AbstractArray) = throw(DimensionMismatch("a 3D material map has three dimensions, not $(ndims(x))"))
# Rank determines whether the input is a list, a voxel map or a stack of maps.
# A wider element type must never turn every voxel into a separate pole.
_yee3_list(x::Real) = (x,)
_yee3_list(x::AbstractVector) = Tuple(x)
_yee3_list(x::AbstractArray{T,3}) where T = (x,)
_yee3_list(x::AbstractArray{T,4}) where T = Tuple(eachslice(x;dims=4))
_yee3_list(x::AbstractArray) = throw(DimensionMismatch("supply a vector of poles, a 3D map or a 4D stack"))
_yee3_list(x) = Tuple(x)
@inline _yee3_sample(x::Real,i) = x
@inline _yee3_sample(x::AbstractArray,i) = @inbounds x[i]

"""
    DebyeModel3D(eps_inf, sigma; strengths=(), relaxation_times=())

Isotropic, nonmagnetic material. Each property may be a scalar or an
`(nx,ny,nz)` voxel map. Supply one relative strength and one relaxation
time in seconds per Debye pole. Conductivity is in S/m. A positive
strength with zero relaxation time contributes instantaneously to the
permittivity. The three outgoing electric edges at a voxel's lower
integer anchor share its material, giving an explicit staircase convention
at interfaces. Array inputs are copied to host memory. For up to eight poles,
the forward solver stores scalar coefficients for homogeneous media. Repeated
voxel materials use an exact coefficient table and one byte per node when
there are at most 255 distinct material tuples and this reduces storage.
"""
struct DebyeModel3D{E,S,D,R}
    eps_inf::E
    sigma::S
    strengths::D
    relaxation_times::R
    function DebyeModel3D(eps_inf,sigma; strengths=(),relaxation_times=())
        ei,sg = _yee3_map(eps_inf),_yee3_map(sigma)
        ds = map(_yee3_map,_yee3_list(strengths))
        ts = map(_yee3_map,_yee3_list(relaxation_times))
        length(ds) == length(ts) || throw(DimensionMismatch("one relaxation time per pole is required"))
        maps = (ei,sg,ds...,ts...)
        shape = nothing
        for (k,v) in pairs(maps)
            ok(x) = isfinite(x) && (k==1 ? x>0 : x>=0)
            (v isa Real ? ok(v) : all(ok,v)) || throw(DomainError(k,"invalid 3D material values"))
            if v isa AbstractArray
                isnothing(shape) || size(v)==shape || throw(DimensionMismatch("3D material map sizes differ"))
                shape = size(v)
            end
        end
        new{typeof(ei),typeof(sg),typeof(ds),typeof(ts)}(ei,sg,ds,ts)
    end
end

const _yee3_components = (:Ex,:Ey,:Ez,:Hx,:Hy,:Hz)

"""
    YeePoint3D(ix, iy, iz, component)

One-based anchor and component on the staggered grid. Electric fields have
a half-cell offset along their component. Magnetic fields have half-cell
offsets along both perpendicular axes. Electric source points must lie on
an updated edge. Receiver points allow all six physical field components.
"""
struct YeePoint3D
    ix::Int
    iy::Int
    iz::Int
    component::Symbol
    function YeePoint3D(ix::Integer,iy::Integer,iz::Integer,component::Symbol)
        component in _yee3_components || throw(ArgumentError("unknown Yee component: $component"))
        new(Int(ix),Int(iy),Int(iz),component)
    end
end

@inline function _yee3_eactive(::Val{C},i,j,k,n) where C
    return (C==1 ? i<n[1] : 1<i<n[1]) && (C==2 ? j<n[2] : 1<j<n[2]) &&
           (C==3 ? k<n[3] : 1<k<n[3])
end

@inline _yee3_active_anchor(i,j,k,n) =
    _yee3_eactive(Val(1),i,j,k,n) || _yee3_eactive(Val(2),i,j,k,n) || _yee3_eactive(Val(3),i,j,k,n)

@inline function _yee3_hactive(::Val{C},i,j,k,n) where C
    return (C==1 || i<n[1]) && (C==2 || j<n[2]) && (C==3 || k<n[3])
end

function _yee3_point(grid::YeeGrid3D,point::YeePoint3D;source=false)
    n = size(grid)
    i,j,k = point.ix,point.iy,point.iz
    u = something(findfirst(==(point.component),_yee3_components))
    all(a -> 1 <= (i,j,k)[a] <= n[a],1:3) || throw(ArgumentError("Yee point lies outside the grid"))
    if source
        u<=3 && _yee3_eactive(Val(u),i,j,k,n) || throw(ArgumentError("source needs an updated electric edge"))
    else
        valid = u<=3 ? (i,j,k)[u]<n[u] : _yee3_hactive(Val(u-3),i,j,k,n)
        valid || throw(ArgumentError("receiver must lie on a physical Yee edge or face"))
    end
    return (i,j,k,u)
end

# A tiny current density can drive a normal field through a large cb.
# Split its exponent across two normal factors. Four extra binary
# orders cover even a density just above floatmin(T)/floatmax(T).
struct _Yee3Drive{T}
    value::T
    factor::T
end

# A longer pulse may have a subnormal tail absent during warm-up. Keep
# one concrete argument type for Enzyme and allocate factors only if used.
struct _Yee3Current{T} <: AbstractVector{_Yee3Drive{T}}
    values::Vector{T}
    factors::Vector{T}
end
Base.size(d::_Yee3Current) = size(d.values)
Base.IndexStyle(::Type{<:_Yee3Current}) = IndexLinear()
@inline Base.getindex(d::_Yee3Current{T},n::Int) where T =
    _Yee3Drive(d.values[n],isempty(d.factors) ? zero(T) : d.factors[n])

@inline _yee3_drive_term(cb,curl,x) = cb*(curl-x)
@inline function _yee3_drive_term(cb,curl,x::_Yee3Drive{T}) where T
    iszero(x.factor) && return cb*(curl-x.value)
    return cb*curl - ((cb*T(0.0625))*x.factor)*x.value
end

# The derivative with respect to cb multiplies the seed by both factors of a
# tiny drive in turn: their own product lies below the Float64 range. Enzyme
# emits derivative code with fast-math flags, which allow a backend to form
# that product first (an aarch64 build returned zero). These rules evaluate
# the derivative in the order written, without fast-math flags.
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
        func::Enzyme.Const{typeof(_yee3_drive_term)}, ::Type{<:Enzyme.Annotation},
        cb::Enzyme.Annotation{T}, curl::Enzyme.Annotation{T},
        x::Enzyme.Annotation{_Yee3Drive{T}}) where {T<:AbstractFloat}
    primal = EnzymeRules.needs_primal(config) ? func.val(cb.val, curl.val, x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

# The survey holds the current fixed. If the drive itself is active,
# its two derivatives can be finite even when d*cb overflows.
@inline function _yee3_drive_bar(d, cb, component)
    a, ea = frexp(d)
    b, eb = frexp(cb)
    c, ec = frexp(component)
    return ldexp(-a*b*c, ea+eb+ec-4)
end

function _yee3_drive_partials(d::T, cb, curl, x::Enzyme.Annotation{_Yee3Drive{T}}) where {T<:AbstractFloat}
    X = x.val
    dcb = !(cb isa Enzyme.Active) ? nothing : iszero(X.factor) ? d*(curl.val - X.value) :
          d*curl.val - ((d*T(0.0625))*X.factor)*X.value
    dcurl = curl isa Enzyme.Active ? d*cb.val : nothing
    dx = if x isa Enzyme.Active
        iszero(X.factor) ? _Yee3Drive(-d*cb.val, zero(T)) :
            _Yee3Drive(_yee3_drive_bar(d, cb.val, X.factor), _yee3_drive_bar(d, cb.val, X.value))
    end
    return (dcb, dcurl, dx)
end

function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
        func::Enzyme.Const{typeof(_yee3_drive_term)}, dret::Enzyme.Active{T}, tape,
        cb::Enzyme.Annotation{T}, curl::Enzyme.Annotation{T},
        x::Enzyme.Annotation{_Yee3Drive{T}}) where {T<:AbstractFloat}
    return _yee3_drive_partials(dret.val, cb, curl, x)
end

function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
        func::Enzyme.Const{typeof(_yee3_drive_term)}, ::Type{<:Enzyme.Const}, tape,
        cb::Enzyme.Annotation{T}, curl::Enzyme.Annotation{T},
        x::Enzyme.Annotation{_Yee3Drive{T}}) where {T<:AbstractFloat}
    return _yee3_drive_partials(zero(T), cb, curl, x)
end

function _yee3_scaled_drive!(samples,volume,density::Vector{T}) where T
    v,ev = frexp(volume)
    factors = zeros(T,length(density))
    for (n,x) in enumerate(samples)
        d = density[n]
        if abs(d) < floatmin(T) && !iszero(x)
            f,e = frexp(float(x))
            shift = fld(e-ev+4,2)
            factors[n] = ldexp(one(T),shift)
            # Zero denotes an unscaled sample. If the factor itself rounds
            # to zero, even floatmax(T) cannot produce a nonzero field.
            # Do not reinterpret the other half as the whole current.
            density[n] = iszero(factors[n]) ? zero(T) : T(ldexp(f/v,e-ev+4-shift))
        end
    end
    return _Yee3Current(density,factors)
end

# The area of the xy face can overflow or lose precision in the subnormal
# range even when the full voxel volume is normal, depending on axis order.
function _yee3_volume(spacing)
    x,y,z = spacing
    area = x*y
    floatmin(Float64) <= area < Inf && return area*z
    a,ea = frexp(x)
    b,eb = frexp(y)
    c,ec = frexp(z)
    return ldexp(a*b*c,ea+eb+ec)
end

function _yee3_density(wave,volume,::Type{T}) where T
    wave isa AbstractVector{<:Real} && !isempty(wave) ||
        throw(ArgumentError("supply a nonempty real source waveform"))
    isfinite(volume) && volume>0 || throw(DomainError(volume,"voxel volume is outside Float64 range"))
    # The time loop submits one scalar per step. Download a device waveform
    # in a single transfer and iterate ordinary host vectors and views directly.
    host = wave isa Union{Vector,AbstractRange} || (wave isa SubArray && parent(wave) isa Array)
    samples = host ? wave : Array(wave)
    density = Vector{T}(undef,length(samples))
    tiny = false
    for (n,x) in enumerate(samples)
        density[n] = x/volume
        tiny |= abs(density[n]) < floatmin(T) && !iszero(x)
    end
    all(isfinite,density) || throw(ArgumentError("source current density must be finite at the requested precision"))
    return tiny ? _yee3_scaled_drive!(samples,volume,density) : _Yee3Current(density,T[])
end

_yee3_uniform(model) = model.eps_inf isa Real && model.sigma isa Real &&
    all(x -> x isa Real,model.strengths) && all(x -> x isa Real,model.relaxation_times)

@inline function _yee3_instant_eps(model,i)
    # Sampling the tuple before indexing it keeps scalar/map mixtures concrete.
    site = _yee3_site_properties(model,i)
    ei = site.eps_inf
    for p in eachindex(site.strengths)
        if iszero(site.relaxation_times[p])
            ei += site.strengths[p]
        end
    end
    return ei
end

function _yee3_validate_model(grid,model)
    dims = size(grid)
    for (j,v) in enumerate((model.eps_inf,model.sigma,model.strengths...,model.relaxation_times...))
        v isa AbstractArray && size(v)!=dims && throw(DimensionMismatch("material must match the Yee grid"))
        ok(x) = isfinite(x) && (j==1 ? x>0 : x>=0)
        (v isa Real ? ok(v) : all(ok,v)) || throw(DomainError(j,"invalid 3D material values"))
    end
    uniform = _yee3_uniform(model)
    min_eps = uniform ? _yee3_instant_eps(model,1) : Inf
    if !uniform
        for (l,I) in enumerate(CartesianIndices(dims))
            i,j,k = Tuple(I)
            _yee3_active_anchor(i,j,k,dims) || continue
            min_eps = min(_yee3_instant_eps(model,l),min_eps)
        end
    end
    limit = sqrt(min_eps)*sqrt(eps0*mu0)/hypot(inv.(grid.spacing)...)
    grid.dt <= limit*(1+8eps(Float64)) || throw(DomainError(grid.dt,"3D material CFL limit is $limit seconds"))
    return min_eps
end

# Exact integral against a linearly interpolated electric field. Computing
# the small difference 1-(1-exp(-r))/r by series retains slow relaxation.
@inline _yee3_stiff(dt,tau) = tau <= dt/750

# 1-(1-exp(-r))/r = r*sum_j (-r)^j/(j+2)!. Below r = 1 both weights are
# differences of numbers near one, so take them from this alternating series;
# terms through r^18 keep the relative rounding error near eps for all r < 1.
const _YEE3_WNEW_SERIES = ntuple(j -> Float64(1/factorial(big(j+1))),18)

@inline function _yee3_relaxation(dt,tau)
    # exp(-750) rounds to zero in Float64. Form tau/dt directly in this
    # limit so both the weight and its derivative survive arbitrarily stiff poles.
    if _yee3_stiff(dt,tau)
        wo = tau/dt
        return zero(wo),one(wo),wo,one(wo)-wo
    end
    r = dt/tau
    a = exp(-r)
    delta = -expm1(-r)
    if r < 1
        wnew = r*evalpoly(-r,_YEE3_WNEW_SERIES)
        wold = delta-wnew
    else
        phi = delta/r
        wnew = 1-phi
        wold = phi-a
    end
    return a,delta,wold,wnew
end

# In the linear limit the weight r/2 or its derivative (r/2)/tau can
# underflow before multiplication by the strength. The reverse of r
# can also form tau^2. Use the linear limit only below rounding error.
@inline _yee3_slow_pole(delta,tau) =
    delta < eps(Float64)/4 && (tau > sqrt(floatmax(Float64)) ||
                               delta < 2floatmin(Float64)*max(1.0,tau))

@inline function _yee3_pole_terms(de,tau,dt)
    z = zero(de)
    if iszero(tau)
        return de,z,z,z,z
    end
    a,delta,wo,wn = _yee3_relaxation(dt,tau)
    # Both linear basis integrals equal r/2 + O(r^2).
    if _yee3_slow_pole(delta,tau)
        drive = _scaled_product_ratio(de,dt,2.0,tau)
        return z,a,delta,drive,drive
    end
    # At zero strength Q remains zero. Retaining a and delta gives the
    # correct one-sided derivative with respect to a newly active strength.
    return z,a,delta,de*wo,de*wn
end

@inline function _yee3_pole_feedback(delta,tau,dt,den,ratio=(/))
    if _yee3_slow_pole(delta,tau) && !iszero(tau)
        # As above, 1-exp(-r) = r to working precision in this range.
        return _scaled_product_ratio(dt,1.0,tau,den)
    end
    return ratio(delta,den)
end

@inline function _yee3_ampere_terms(einf,sigma,bold,bnew,dt,ratio=(/))
    loss = sigma*(dt/(2eps0))
    denominator = einf+bnew+loss
    return ratio(einf-bold-loss,denominator),ratio(dt/eps0,denominator),denominator
end

# The pole terms of cell `i`, pole after pole. A model may mix scalar and
# voxel-map poles in one tuple, so the poles are walked by recursion over the
# tuple, which compiles to straight-line code for every pole. Return the
# common denominator through the same calls to form each feedback term
# with its own relaxation time, without a separate array or second walk.
@inline function _yee3_pole_cell!(dc,i,cells,dt,::Tuple{},::Tuple{},p,einf,sigma,bold,bnew)
    @inbounds dc.ca[i],dc.cb[i],den = _yee3_ampere_terms(einf,sigma,bold,bnew,dt)
    return den
end
@inline function _yee3_pole_cell!(dc,i,cells,dt,strengths::Tuple,times::Tuple,p,einf,sigma,bold,bnew)
    de = _yee3_sample(first(strengths),i)
    tau = _yee3_sample(first(times),i)
    instant,a,delta,b0,b2 = _yee3_pole_terms(de,tau,dt)
    ix = i + (p-1)*cells
    @inbounds dc.c1[ix],dc.c0[ix],dc.c2[ix] = a,b0,b2
    den = _yee3_pole_cell!(dc,i,cells,dt,Base.tail(strengths),Base.tail(times),p+1,
                           einf+instant,sigma,bold+b0,bnew+b2)
    @inbounds dc.cp[ix] = _yee3_pole_feedback(delta,tau,dt,den)
    return den
end

function _yee3_coefficients(grid,model,::Type{T}=Float64; dims=size(grid)) where T
    np = length(model.strengths)
    # Every cell, including padding, writes ca and cb once. Each pole
    # writes all four of its coefficients, even at zero strength or time.
    ca,cb = (Array{T}(undef,dims) for _ in 1:2)
    cp,c1,c0,c2 = (Array{T}(undef,dims...,np) for _ in 1:4)
    dc = (; ca,cb,cp,c1,c0,c2)
    cells = length(ca)
    @inbounds for i in eachindex(ca)
        einf = _yee3_sample(model.eps_inf,i)
        sigma = _yee3_sample(model.sigma,i)
        _yee3_pole_cell!(dc,i,cells,grid.dt,model.strengths,model.relaxation_times,
                         1,einf,sigma,0.0,0.0)
    end
    return dc
end

function _yee3_axis_profile(grid,axis,magnetic,::Type{T}) where T
    n,p = size(grid)[axis],grid.npml[axis]
    b,c,ik = zeros(T,n),zeros(T,n),ones(T,n)
    iszero(p) && return (; b,c,ik)
    sigma_max = _pml_peak(-log(grid.reflection),grid.order,2eta0*p,grid.spacing[axis])
    for i in 1:n
        d = magnetic ? _pml_distance_h(i,n,p) : _pml_distance_e(i,n,p)
        d <= 0 && continue
        s,k,alpha = _pml_profile(d,p,grid.order,sigma_max,grid.kappa_max,grid.alpha_max)
        exponent = _pml_exponent(s,k,alpha,grid.dt)
        b[i] = exp(exponent)
        if !iszero(s)
            change = expm1(exponent)
            denominator = k*(s+k*alpha)
            # A small conductivity can cancel in the ratio even when its
            # product with the exponential change has already underflowed.
            numerator = s*change
            c[i] = if !isfinite(denominator) || denominator < floatmin(Float64)
                _pml_scaled_gain(s,k,alpha,change)
            elseif abs(numerator) < floatmin(Float64)
                (s/denominator)*change
            else
                numerator/denominator
            end
        end
        ik[i] = inv(k)
    end
    all(isfinite,b) && all(isfinite,c) && all(>(zero(T)),ik) ||
        throw(DomainError(T,"CPML profile exceeds the requested field precision"))
    return (; b,c,ik)
end

_yee3_host_storage(backend) = backend isa Union{Nothing,KA.CPU}
_yee3_upload(::Union{Nothing,KA.CPU},a) = a
_yee3_upload(backend,a) = _upload(backend,eltype(a),a)
_yee3_zeros(::Nothing,T,dims) = zeros(T,dims)
_yee3_zeros(backend,T,dims) = KA.zeros(backend,T,dims...)
_yee3_allocate(::Nothing,T,dims) = Array{T}(undef,dims)
_yee3_allocate(backend,T,dims) = KA.allocate(backend,T,dims)
_yee3_synchronize(::Nothing) = nothing
_yee3_synchronize(backend) = KA.synchronize(backend)

@inline function _yee3_site_properties(model,i)
    vals(maps) = map(a -> _yee3_sample(a,i),maps)
    return (eps_inf=_yee3_sample(model.eps_inf,i),sigma=_yee3_sample(model.sigma,i),
            strengths=vals(model.strengths),relaxation_times=vals(model.relaxation_times))
end

function _yee3_material_table(grid,model,T)
    # A single byte covers up to 255 distinct constitutive parameter sets.
    # Continuous maps take the voxelwise path as soon as this bound is exceeded.
    cells = prod(size(grid))
    # Layered models repeat the same tuple on consecutive cells. Look up
    # the first cell of each run and compare all properties exactly.
    previous = _yee3_site_properties(model,1)
    lookup = Dict(previous=>0x01)
    entries = typeof(previous)[]
    push!(entries,previous)
    for i in 2:cells
        site = _yee3_site_properties(model,i)
        site === previous && continue
        previous = site
        key = get(lookup,site,0x00)
        if iszero(key)
            length(entries)<typemax(UInt8) || return nothing
            push!(entries,site)
            lookup[site] = UInt8(length(entries))
        end
    end
    # Allocate an ID volume only if it reduces the final field-precision
    # coefficient payload. Rejected continuous maps use bounded scratch space.
    coefficient_bytes = (2+4length(model.strengths))*sizeof(T)
    if length(entries)>1 && cells-length(entries)<=cells÷coefficient_bytes
        return nothing
    end
    id = if length(entries)>1
        ids = Array{UInt8}(undef,size(grid))
        previous = first(entries)
        key = 0x01
        @inbounds for i in eachindex(ids)
            site = _yee3_site_properties(model,i)
            if site !== previous
                key = lookup[site]
                previous = site
            end
            ids[i] = key
        end
        ids
    end
    table = (eps_inf=[s.eps_inf for s in entries],sigma=[s.sigma for s in entries],
             strengths=ntuple(p -> [s.strengths[p] for s in entries],length(model.strengths)),
             relaxation_times=ntuple(p -> [s.relaxation_times[p] for s in entries],length(model.strengths)))
    return (;table,id)
end

# No field update reads a coefficient at an anchor with no active edge.
# A table entry can also belong to an active anchor, so establish ownership
# before replacing unused entries. Only exceptional coefficients need this scan.
function _yee3_clear_unused!(dc,dims,tabulated)
    count = length(dc.cb)
    count == 1 && return nothing
    used = falses(count)
    ids = isnothing(tabulated) ? nothing : tabulated.id
    for (l,I) in enumerate(CartesianIndices(dims))
        _yee3_active_anchor(Tuple(I)...,dims) || continue
        used[isnothing(ids) ? l : Int(ids[l])] = true
    end
    for i in eachindex(used)
        used[i] && continue
        dc.ca[i],dc.cb[i] = 0,1
        for p in axes(dc.cp,4)
            k = i+(p-1)*count
            dc.cp[k],dc.c1[k],dc.c0[k],dc.c2[k] = 0,0,0,0
        end
    end
    return nothing
end

_yee3_valid_coefficients(dc) = all(a->all(isfinite,a),dc) && all(>(0),dc.cb)

function _yee3_prepare(grid,model,backend,::Type{T}; compact=false) where T
    T in (Float32,Float64) || throw(ArgumentError("3D field precision must be Float32 or Float64"))
    native = isnothing(backend)
    if !native
        backend isa KA.Backend || throw(ArgumentError("supply a KernelAbstractions backend"))
        T===Float64 && !KA.supports_float64(backend) && throw(ArgumentError("backend requires Float32 precision"))
    end
    min_eps = _yee3_validate_model(grid,model)
    upload(a) = _yee3_upload(backend,a)
    # A homogeneous forward solve reads the same small set of scalars at every
    # edge. Keep voxel arrays for material differentiation and for long pole
    # lists, which could exceed device kernel argument limits if passed inline.
    homogeneous = compact && _yee3_uniform(model) && length(model.strengths)<=8
    tabulated = compact && !homogeneous && length(model.strengths)<=8 ? _yee3_material_table(grid,model,T) : nothing
    material = isnothing(tabulated) ? model : tabulated.table
    dims = homogeneous ? (1,1,1) : (isnothing(tabulated) ? size(grid) : (length(material.eps_inf),1,1))
    host_coeffs = _yee3_coefficients(grid,material,T;dims)
    if !_yee3_valid_coefficients(host_coeffs)
        _yee3_clear_unused!(host_coeffs,size(grid),tabulated)
        _yee3_valid_coefficients(host_coeffs) ||
            throw(ArgumentError("material coefficients exceed the requested field precision"))
    end
    if homogeneous || (!isnothing(tabulated) && length(material.eps_inf)==1)
        dc = map(a -> ndims(a)==3 ? only(a) : Tuple(vec(a)),host_coeffs)
    elseif !isnothing(tabulated)
        function table_coefficients(a)
            ndims(a)==3 && return upload(vec(a))
            return ntuple(p -> upload(vec(a[:,:,:,p])),length(model.strengths))
        end
        table = map(table_coefficients,host_coeffs)
        dc = (;table...,id=upload(tabulated.id))
    else
        dc = map(upload,host_coeffs)
    end
    profile(axis,h) = map(upload,_yee3_axis_profile(grid,axis,h,T))
    profiles = (e=ntuple(axis->profile(axis,false),3),h=ntuple(axis->profile(axis,true),3))
    g = (n=size(grid),p=grid.npml,pml_axes=Val(map(>(0),grid.npml)),
         invh=T.(inv.(grid.spacing)),dtmu=T(grid.dt/mu0),epsdt=T(eps0/grid.dt),
         poles=Val(length(model.strengths)))
    all(x->isfinite(x) && x>0,(g.invh...,g.dtmu,g.epsdt)) ||
        throw(ArgumentError("grid coefficients exceed the requested field precision"))
    # Smaller grids benefit from a serial loop. For larger grids each task
    # owns one or more complete xy planes and synchronization separates curls.
    # Below about a thousand cells per task the threaded step is slower than the
    # serial one (two threads: 1.7x at 512 cells, 1.1x at 1728, 0.9x at 4096).
    threaded = Threads.nthreads()>1 && prod(g.n)>=1024min(Threads.nthreads(),grid.nz)
    threads = (32,4,2)
    # Flushing a subnormal coefficient can erase a normal product (e.g. cb*J).
    # Decide once per model, before the native forward and reverse sweeps.
    tiny(a) = any(issubnormal,a)
    flush = native && !any(tiny,host_coeffs) && !tiny((g.invh...,g.dtmu,g.epsdt)) &&
            !any(p -> any(tiny,p), (profiles.e...,profiles.h...))
    # Unused anchors can have arbitrarily large coefficients. Only edges
    # covered by the CFL check contribute to the transpose. Bound their cb
    # by the instantaneous permittivity, allowing for coefficient rounding.
    max_cb = T===Float32 ? min(Float64(maximum(host_coeffs.cb)),2*(grid.dt/eps0)/min_eps) : 0.
    return (; backend,native=Val(native),threaded,flush,g,dc,profiles,max_cb,
            hkernel=native ? nothing : _yee3_hkernel!(backend,threads),
            ekernel=native ? nothing : _yee3_ekernel!(backend,threads),
            gather=native ? nothing : _yee3_gather!(backend,128))
end

function _yee3_state(backend,g,np,::Type{T};pad_e=false) where T
    full() = _yee3_zeros(backend,T,g.n)
    pole() = _yee3_zeros(backend,T,(g.n...,np))
    dimaxes = (2,3,3,1,1,2)
    function strip(a,pad)
        width = 2g.p[a] + (pad && g.p[a]>0 ? 2 : 0)
        return _yee3_zeros(backend,T,ntuple(k->k==a ? width : g.n[k],3))
    end
    return (E=ntuple(_->full(),3), H=ntuple(_->full(),3), Q=ntuple(_->pole(),3),
            psiH=map(a->strip(a,false),dimaxes), psiE=map(a->strip(a,pad_e),dimaxes))
end

# A raw link difference is stretched before division by the grid spacing.
# Memory is compact in its derivative direction, including the two faces.
@inline _yee3_pml_active(::Val{P},::Val{A}) where {P,A} = P[A]

@inline function _yee3_stretch!(mem,profiles,g,::Val{A},::Val{H},i,j,k,d) where {A,H}
    _yee3_pml_active(g.pml_axes,Val(A)) || return d*g.invh[A]
    axisindex = A==1 ? i : (A==2 ? j : k)
    slot = H ? _hstrip(axisindex,g.n[A],g.p[A]) : _estrip(axisindex,g.n[A],g.p[A])
    if slot!=0
        ii,jj,kk = A==1 ? slot : i, A==2 ? slot : j, A==3 ? slot : k
        pr = profiles[A]
        @inbounds begin
            psi = pr.b[axisindex]*mem[ii,jj,kk] + pr.c[axisindex]*d
            mem[ii,jj,kk] = psi
            d = pr.ik[axisindex]*d + psi
        end
    end
    return d*g.invh[A]
end

@inline function _yee3_hcomponent!(s,profiles,g,::Val{C},i,j,k) where C
    _yee3_hactive(Val(C),i,j,k,g.n) || return nothing
    A,B = mod1(C+1,3),mod1(C+2,3)
    @inbounds begin
        da = s.E[B][i+(A==1),j+(A==2),k+(A==3)] - s.E[B][i,j,k]
        db = s.E[A][i+(B==1),j+(B==2),k+(B==3)] - s.E[A][i,j,k]
        wa = _yee3_stretch!(s.psiH[2C-1],profiles.h,g,Val(A),Val(true),i,j,k,da)
        wb = _yee3_stretch!(s.psiH[2C],profiles.h,g,Val(B),Val(true),i,j,k,db)
        s.H[C][i,j,k] -= g.dtmu*(wa-wb)
    end
    return nothing
end

@inline function _yee3_hnode!(s,profiles,g,i,j,k)
    _yee3_hcomponent!(s,profiles,g,Val(1),i,j,k)
    _yee3_hcomponent!(s,profiles,g,Val(2),i,j,k)
    _yee3_hcomponent!(s,profiles,g,Val(3),i,j,k)
    return nothing
end

@inline _yee3_material_index(dc,i,j,k) = hasproperty(dc,:id) ? Int(@inbounds dc.id[i,j,k]) : CartesianIndex(i,j,k)
@inline _yee3_coeff(a::AbstractArray,index) = @inbounds a[index]
@inline _yee3_coeff(a::Real,index) = a
@inline _yee3_coeff(a::AbstractArray,index,p) = @inbounds a[index,p]
@inline _yee3_coeff(a::Tuple,index,p) = @inbounds _yee3_coeff(a[p],index)
@inline _yee3_poles(a::AbstractArray) = axes(a,4)
@inline _yee3_poles(a::Tuple) = eachindex(a)

@inline function _yee3_ecomponent!(s,dc,profiles,g,source,amplitude,::Val{C},i,j,k,material) where C
    _yee3_eactive(Val(C),i,j,k,g.n) || return nothing
    A,B = mod1(C+1,3),mod1(C+2,3)
    @inbounds begin
        da = s.H[B][i,j,k] - s.H[B][i-(A==1),j-(A==2),k-(A==3)]
        db = s.H[A][i,j,k] - s.H[A][i-(B==1),j-(B==2),k-(B==3)]
        wa = _yee3_stretch!(s.psiE[2C-1],profiles.e,g,Val(A),Val(false),i,j,k,da)
        wb = _yee3_stretch!(s.psiE[2C],profiles.e,g,Val(B),Val(false),i,j,k,db)
        cb = _yee3_coeff(dc.cb,material)
        at_source = source[4]==C && i==source[1] && j==source[2] && k==source[3]
        update = at_source ? _yee3_drive_term(cb,wa-wb,amplitude) : cb*(wa-wb)
        old = s.E[C][i,j,k]
        new = _yee3_coeff(dc.ca,material)*old + update
        for p in _yee3_poles(dc.cp)
            new += _yee3_coeff(dc.cp,material,p)*s.Q[C][i,j,k,p]
        end
        s.E[C][i,j,k] = new
        for p in _yee3_poles(dc.cp)
            s.Q[C][i,j,k,p] = _yee3_coeff(dc.c1,material,p)*s.Q[C][i,j,k,p] +
                                _yee3_coeff(dc.c0,material,p)*old + _yee3_coeff(dc.c2,material,p)*new
        end
    end
    return nothing
end

@inline function _yee3_enode!(s,dc,profiles,g,source,amplitude,i,j,k)
    material = _yee3_material_index(dc,i,j,k)
    _yee3_ecomponent!(s,dc,profiles,g,source,amplitude,Val(1),i,j,k,material)
    _yee3_ecomponent!(s,dc,profiles,g,source,amplitude,Val(2),i,j,k,material)
    _yee3_ecomponent!(s,dc,profiles,g,source,amplitude,Val(3),i,j,k,material)
    return nothing
end

@inline function _yee3_read_at(e,h,index,u)
    # Literal component indices allow accelerator compilers to keep the six
    # array descriptors out of per-thread local memory.
    @inbounds begin
        u==1 && return e[1][index]
        u==2 && return e[2][index]
        u==3 && return e[3][index]
        u==4 && return h[1][index]
        u==5 && return h[2][index]
        return h[3][index]
    end
end

@inline _yee3_read(s,i,j,k,u) = _yee3_read_at(s.E,s.H,CartesianIndex(i,j,k),u)

# A device step records without a kernel of its own. The magnetic kernel of
# step n leaves E and the polarizations unchanged, so its threads record the
# electric receivers and the reverse-sweep tape of step n-1 (`late`); the
# electric kernel leaves H unchanged, so its threads record the magnetic
# receivers of step n (`early`). Thread t takes entries t, t+stride, ...,
# where stride is the number of threads (receivers may outnumber cells). The
# caller records the last step after the loop.
@inline _yee3_late!(::Nothing,s,t) = nothing
@inline function _yee3_late!(late,s,t)
    @inbounds begin
        rec = late.rec
        if !isnothing(rec)
            r = t
            while r <= length(rec.components)
                c = rec.components[r]
                c <= 3 && (rec.values[late.n,r] = _yee3_read_at(s.E,s.H,rec.nodes[r],c))
                r += late.stride
            end
        end
        tape = late.tape
        if !isnothing(tape)
            k = t
            while k <= size(tape.tape,1)
                cell = tape.cells[k]
                _r3_save_component!(tape.tape,tape.qtape,s.E[1],s.Q[1],k,cell,1,late.n,tape.nvoxels)
                _r3_save_component!(tape.tape,tape.qtape,s.E[2],s.Q[2],k,cell,2,late.n,tape.nvoxels)
                _r3_save_component!(tape.tape,tape.qtape,s.E[3],s.Q[3],k,cell,3,late.n,tape.nvoxels)
                k += late.stride
            end
        end
    end
    return nothing
end

@inline _yee3_early!(::Nothing,s,t) = nothing
@inline function _yee3_early!(early,s,t)
    @inbounds begin
        rec = early.rec
        r = t
        while r <= length(rec.components)
            c = rec.components[r]
            c >= 4 && (rec.values[early.n,r] = _yee3_read_at(s.E,s.H,rec.nodes[r],c))
            r += early.stride
        end
    end
    return nothing
end

@kernel function _yee3_hkernel!(s,profiles,g,late)
    i,j,k = @index(Global,NTuple)
    _yee3_late!(late,s,@index(Global,Linear))
    _yee3_hnode!(s,profiles,g,i,j,k)
end

@kernel function _yee3_ekernel!(s,dc,profiles,g,source,amplitude,early)
    i,j,k = @index(Global,NTuple)
    _yee3_early!(early,s,@index(Global,Linear))
    _yee3_enode!(s,dc,profiles,g,source,amplitude,i,j,k)
end

@kernel function _yee3_gather!(e,h,rec,n)
    r = @index(Global,Linear)
    @inbounds rec.values[n,r] = _yee3_read_at(e,h,rec.nodes[r],rec.components[r])
end

# ── Region loops of the native CPU step ───────────────────────────────
# A field component is advanced over nine rectangular regions: interior or
# CPML strip along each of its two curl directions. Passing `nothing` or
# the strip memory selects the recurrence when the loop is compiled, so no
# loop body tests the position of a cell. The reverse pass generated by
# Enzyme then stores no branch history. The arithmetic of each edge matches
# the device kernels operation for operation.
# Inside a strip the stretching coefficients depend on the index along the
# strip normal only. They are read once per grid line (`_yee3_line`) at the loop
# level of that index, so that the reverse pass generated by Enzyme records them
# once per line instead of once per cell, except along x, the innermost index.
@inline _yee3_line(::Nothing,pr,ax) = nothing
@inline _yee3_line(mem,pr,ax) = @inbounds (pr.b[ax],pr.c[ax],pr.ik[ax])
@inline _yee3_tile_stretch(::Nothing,line,invh,d,i,j,k) = d*invh
@inline function _yee3_tile_stretch(mem,line,invh,d,i,j,k)
    b,c,ik = line
    @inbounds begin
        psi = b*mem[i,j,k] + c*d
        mem[i,j,k] = psi
        return (ik*d + psi)*invh
    end
end

# Loop ranges in storage order for curl directions A and B of component C.
# `planes` restricts the third index to the z planes owned by one task.
@inline function _yee3_tile_ranges(::Val{C},ra,rb,rc,planes) where C
    A,B = mod1(C+1,3),mod1(C+2,3)
    r = ntuple(axis -> axis==A ? ra : (axis==B ? rb : rc),Val(3))
    return r[1],r[2],intersect(r[3],planes)
end

# A rectangular `for` nest over unit ranges with a block of statements at the start of every level
# but the innermost: `@_tile_loops mode (kblock, jblock) for k in rk, j in rj, i in ri ... end`.
# A block runs once per value of its index, before the levels inside it, so that the CPML values
# of a line are looked up once per line. Mode `plain` keeps plain `for` loops. Mode `ivdep` makes
# the innermost level `@simd ivdep`, so that the short lines of the CPML strips vectorize; use it
# only where no iteration writes what another reads, and never in code that Enzyme differentiates:
# the reverse of a difference writes to neighbours. The body cannot contain `break` or `continue`.
macro _tile_loops(mode, levels, loop)
    mode in (:plain,:ivdep) || throw(ArgumentError("@_tile_loops mode must be plain or ivdep"))
    Meta.isexpr(loop,:for) || throw(ArgumentError("@_tile_loops expects a for loop"))
    specs = Meta.isexpr(loop.args[1],:block) ? loop.args[1].args : Any[loop.args[1]]
    pre = Meta.isexpr(levels,:tuple) ? levels.args : Any[levels]
    length(pre) == length(specs)-1 || throw(ArgumentError("one block per outer level is required"))
    (_has_jump(loop.args[2]) || any(_has_jump,pre)) && throw(ArgumentError("@_tile_loops bodies cannot break or continue"))
    function nest(simd::Bool)
        index,range = specs[end].args
        inner = Expr(:for,Expr(:(=),index,range),loop.args[2])
        ex = simd ? Expr(:macrocall,Symbol("@simd"),__source__,:ivdep,inner) : inner
        for level in length(specs)-1:-1:1
            index,range = specs[level].args
            ex = Expr(:for,Expr(:(=),index,range),Expr(:block,pre[level],ex))
        end
        return ex
    end
    mode === :plain && return esc(Expr(:block,nest(false),nothing))
    # Also protect direct calls to a fast tile, independently of the caller.
    return esc(quote
        if Enzyme.within_autodiff()
            $(nest(false))
        else
            $(nest(true))
        end
        nothing
    end)
end
_has_jump(ex) = ex isa Expr && (ex.head in (:break,:continue) || any(_has_jump,ex.args))

# The `_simd` tiles let the short lines of the CPML strips vectorize. No tile
# iteration writes what another reads, but Enzyme differentiates the plain tiles
# (through `_ad3_block!`), so only the forward solver uses the `_simd` ones.
for (name,mode) in ((:_yee3_htile!,:plain),(:_yee3_htile_simd!,:ivdep))
    @eval function $name(H,EB,EA,mema,memb,pa,pb,invha,invhb,dtmu,::Val{C},
                          ri,rj,rk,offa,offb) where C
        A,B = mod1(C+1,3),mod1(C+2,3)
        # An absent strip gives an empty region. Returning here keeps empty inner
        # loops out of the reverse pass.
        (isempty(ri) || isempty(rj) || isempty(rk)) && return nothing
        @inbounds @_tile_loops $mode (begin
            lak = A==3 ? _yee3_line(mema,pa,k) : nothing
            lbk = B==3 ? _yee3_line(memb,pb,k) : nothing
        end, begin
            laj = A==2 ? _yee3_line(mema,pa,j) : lak
            lbj = B==2 ? _yee3_line(memb,pb,j) : lbk
        end) for k in rk, j in rj, i in ri
            la = A==1 ? _yee3_line(mema,pa,i) : laj
            lb = B==1 ? _yee3_line(memb,pb,i) : lbj
            da = EB[i+(A==1),j+(A==2),k+(A==3)] - EB[i,j,k]
            db = EA[i+(B==1),j+(B==2),k+(B==3)] - EA[i,j,k]
            wa = _yee3_tile_stretch(mema,la,invha,da,A==1 ? i-offa : i,A==2 ? j-offa : j,A==3 ? k-offa : k)
            wb = _yee3_tile_stretch(memb,lb,invhb,db,B==1 ? i-offb : i,B==2 ? j-offb : j,B==3 ? k-offb : k)
            H[i,j,k] -= dtmu*(wa-wb)
        end
        return nothing
    end
end

function _yee3_hsweep!(s,profiles,g,v::Val{C},planes,tile::F=_yee3_htile!) where {C,F}
    A,B = mod1(C+1,3),mod1(C+2,3)
    n,p = g.n,g.p
    H,EB,EA = s.H[C],s.E[B],s.E[A]
    ma,mb = s.psiH[2C-1],s.psiH[2C]
    pa,pb = profiles.h[A],profiles.h[B]
    ha,hb,dtmu = g.invh[A],g.invh[B],g.dtmu
    rc = 1:n[C]
    # Low strip, interior and high strip of the magnetic half-cells.
    a1,a2,a3 = 1:p[A],(p[A]+1):(n[A]-p[A]-1),(n[A]-p[A]):(n[A]-1)
    b1,b2,b3 = 1:p[B],(p[B]+1):(n[B]-p[B]-1),(n[B]-p[B]):(n[B]-1)
    oa,ob = n[A]-2p[A]-1,n[B]-2p[B]-1
    tile(H,EB,EA,ma,mb,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a1,b1,rc,planes)...,0,0)
    tile(H,EB,EA,nothing,mb,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a2,b1,rc,planes)...,0,0)
    tile(H,EB,EA,ma,mb,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a3,b1,rc,planes)...,oa,0)
    tile(H,EB,EA,ma,nothing,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a1,b2,rc,planes)...,0,0)
    tile(H,EB,EA,nothing,nothing,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a2,b2,rc,planes)...,0,0)
    tile(H,EB,EA,ma,nothing,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a3,b2,rc,planes)...,oa,0)
    tile(H,EB,EA,ma,mb,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a1,b3,rc,planes)...,0,ob)
    tile(H,EB,EA,nothing,mb,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a2,b3,rc,planes)...,0,ob)
    tile(H,EB,EA,ma,mb,pa,pb,ha,hb,dtmu,v,_yee3_tile_ranges(v,a3,b3,rc,planes)...,oa,ob)
    return nothing
end

# Straight-line sums over the poles. A loop with a run-time trip count, or a
# call that is not inlined, makes the reverse pass allocate once per cell.
@generated function _yee3_feedback(new,cp,Q,m,i,j,k,::Val{N}) where N
    ex = :new
    for q in 1:N
        ex = :($ex + _yee3_coeff(cp,m,$q)*Q[i,j,k,$q])
    end
    return Expr(:block,Expr(:meta,:inline),:(@inbounds $ex))
end

@generated function _yee3_relax!(Q,c1,c0,c2,old,new,m,i,j,k,::Val{N}) where N
    body = [:(Q[i,j,k,$q] = _yee3_coeff(c1,m,$q)*Q[i,j,k,$q] + _yee3_coeff(c0,m,$q)*old +
                              _yee3_coeff(c2,m,$q)*new) for q in 1:N]
    return Expr(:block,Expr(:meta,:inline),:(@inbounds $(Expr(:block,body...))),:(return nothing))
end

for (name,mode) in ((:_yee3_etile!,:plain),(:_yee3_etile_simd!,:ivdep))
    @eval function $name(E,Q,HB,HA,mema,memb,pa,pb,invha,invhb,amp,pol,::Val{C},np::Val,
                          ri,rj,rk,offa,offb) where C
        A,B = mod1(C+1,3),mod1(C+2,3)
        ca,cb,cp = amp.ca,amp.cb,amp.cp
        c1,c0,c2 = pol.c1,pol.c0,pol.c2
        (isempty(ri) || isempty(rj) || isempty(rk)) && return nothing
        @inbounds @_tile_loops $mode (begin
            lak = A==3 ? _yee3_line(mema,pa,k) : nothing
            lbk = B==3 ? _yee3_line(memb,pb,k) : nothing
        end, begin
            laj = A==2 ? _yee3_line(mema,pa,j) : lak
            lbj = B==2 ? _yee3_line(memb,pb,j) : lbk
        end) for k in rk, j in rj, i in ri
            la = A==1 ? _yee3_line(mema,pa,i) : laj
            lb = B==1 ? _yee3_line(memb,pb,i) : lbj
            da = HB[i,j,k] - HB[i-(A==1),j-(A==2),k-(A==3)]
            db = HA[i,j,k] - HA[i-(B==1),j-(B==2),k-(B==3)]
            wa = _yee3_tile_stretch(mema,la,invha,da,A==1 ? i-offa : i,A==2 ? j-offa : j,A==3 ? k-offa : k)
            wb = _yee3_tile_stretch(memb,lb,invhb,db,B==1 ? i-offb : i,B==2 ? j-offb : j,B==3 ? k-offb : k)
            forcing = wa-wb
            m = _yee3_material_index(amp,i,j,k)
            old = E[i,j,k]
            new = _yee3_feedback(_yee3_coeff(ca,m)*old + _yee3_coeff(cb,m)*forcing,cp,Q,m,i,j,k,np)
            E[i,j,k] = new
            _yee3_relax!(Q,c1,c0,c2,old,new,m,i,j,k,np)
        end
        return nothing
    end
end

function _yee3_esweep!(s,amp,pol,profiles,g,v::Val{C},planes,tile::F=_yee3_etile!) where {C,F}
    A,B = mod1(C+1,3),mod1(C+2,3)
    n,p,np = g.n,g.p,g.poles
    E,Q,HB,HA = s.E[C],s.Q[C],s.H[B],s.H[A]
    ma,mb = s.psiE[2C-1],s.psiE[2C]
    pa,pb = profiles.e[A],profiles.e[B]
    ha,hb = g.invh[A],g.invh[B]
    rc = 1:(n[C]-1)
    # The outer tangential electric edges are fixed, so each range starts at 2.
    a1,a2,a3 = 2:p[A],max(2,p[A]+1):min(n[A]-1,n[A]-p[A]),(n[A]-p[A]+1):(n[A]-1)
    b1,b2,b3 = 2:p[B],max(2,p[B]+1):min(n[B]-1,n[B]-p[B]),(n[B]-p[B]+1):(n[B]-1)
    oa,ob = n[A]-2p[A],n[B]-2p[B]
    tile(E,Q,HB,HA,ma,mb,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a1,b1,rc,planes)...,0,0)
    tile(E,Q,HB,HA,nothing,mb,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a2,b1,rc,planes)...,0,0)
    tile(E,Q,HB,HA,ma,mb,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a3,b1,rc,planes)...,oa,0)
    tile(E,Q,HB,HA,ma,nothing,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a1,b2,rc,planes)...,0,0)
    tile(E,Q,HB,HA,nothing,nothing,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a2,b2,rc,planes)...,0,0)
    tile(E,Q,HB,HA,ma,nothing,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a3,b2,rc,planes)...,oa,0)
    tile(E,Q,HB,HA,ma,mb,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a1,b3,rc,planes)...,0,ob)
    tile(E,Q,HB,HA,nothing,mb,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a2,b3,rc,planes)...,0,ob)
    tile(E,Q,HB,HA,ma,mb,pa,pb,ha,hb,amp,pol,v,np,_yee3_tile_ranges(v,a3,b3,rc,planes)...,oa,ob)
    return nothing
end

@inline function _yee3_hsweeps!(s,profiles,g,planes)
    _yee3_hsweep!(s,profiles,g,Val(1),planes)
    _yee3_hsweep!(s,profiles,g,Val(2),planes)
    _yee3_hsweep!(s,profiles,g,Val(3),planes)
    return nothing
end

@inline function _yee3_esweeps!(s,amp,pol,profiles,g,planes)
    _yee3_esweep!(s,amp,pol,profiles,g,Val(1),planes)
    _yee3_esweep!(s,amp,pol,profiles,g,Val(2),planes)
    _yee3_esweep!(s,amp,pol,profiles,g,Val(3),planes)
    return nothing
end

# The forward solver advances all three components one z plane at a time, so
# that a plane of the fields, memories and coefficients is still in cache for
# the next component, with the vectorizable tiles. The updates of one phase
# are independent of each other (as in the threaded step), so the bits equal
# those of `_yee3_native_step!`, which Enzyme differentiates.
@inline function _yee3_fast_hphase!(s,profiles,g,planes)
    for k in planes
        plane = k:k
        _yee3_hsweep!(s,profiles,g,Val(1),plane,_yee3_htile_simd!)
        _yee3_hsweep!(s,profiles,g,Val(2),plane,_yee3_htile_simd!)
        _yee3_hsweep!(s,profiles,g,Val(3),plane,_yee3_htile_simd!)
    end
    return nothing
end

@inline function _yee3_fast_ephase!(s,amp,pol,profiles,g,planes)
    for k in planes
        plane = k:k
        _yee3_esweep!(s,amp,pol,profiles,g,Val(1),plane,_yee3_etile_simd!)
        _yee3_esweep!(s,amp,pol,profiles,g,Val(2),plane,_yee3_etile_simd!)
        _yee3_esweep!(s,amp,pol,profiles,g,Val(3),plane,_yee3_etile_simd!)
    end
    return nothing
end

# The impressed current enters Ampère's law at one edge. The region loops
# advance that edge without the current. Its electric field, polarization
# and CPML memories are then restored and the edge is advanced once more with
# the current density subtracted inside the curl, in the order of the device
# kernels. A different subnormal mode on a device can change intermediate
# values as well as the recorded fields.
@inline function _yee3_strip_slot(g,::Val{A},i,j,k) where A
    slot = _yee3_pml_active(g.pml_axes,Val(A)) ?
           _estrip(A==1 ? i : (A==2 ? j : k),g.n[A],g.p[A]) : 0
    return slot,(A==1 ? slot : i,A==2 ? slot : j,A==3 ? slot : k)
end

@generated function _yee3_pole_values(Q,i,j,k,::Val{N}) where N
    return Expr(:block,Expr(:meta,:inline),:(@inbounds $(Expr(:tuple,(:(Q[i,j,k,$q]) for q in 1:N)...))))
end

@generated function _yee3_pole_restore!(Q,values,i,j,k,::Val{N}) where N
    body = [:(Q[i,j,k,$q] = values[$q]) for q in 1:N]
    return Expr(:block,Expr(:meta,:inline),:(@inbounds $(Expr(:block,body...))),:(return nothing))
end

@inline function _yee3_hold_edge(s,g,source,::Val{C}) where C
    i,j,k = source[1],source[2],source[3]
    A,B = mod1(C+1,3),mod1(C+2,3)
    sa,ia = _yee3_strip_slot(g,Val(A),i,j,k)
    sb,ib = _yee3_strip_slot(g,Val(B),i,j,k)
    E = s.E[C]
    @inbounds begin
        psia = sa==0 ? zero(eltype(E)) : s.psiE[2C-1][ia...]
        psib = sb==0 ? zero(eltype(E)) : s.psiE[2C][ib...]
        return E[i,j,k],_yee3_pole_values(s.Q[C],i,j,k,g.poles),psia,psib
    end
end

@inline function _yee3_hold_source(s,g,source)
    u = source[4]
    u==1 && return _yee3_hold_edge(s,g,source,Val(1))
    u==2 && return _yee3_hold_edge(s,g,source,Val(2))
    return _yee3_hold_edge(s,g,source,Val(3))
end

@inline function _yee3_drive_edge!(s,amp,pol,profiles,g,source,amplitude,held,::Val{C}) where C
    i,j,k = source[1],source[2],source[3]
    A,B = mod1(C+1,3),mod1(C+2,3)
    sa,ia = _yee3_strip_slot(g,Val(A),i,j,k)
    sb,ib = _yee3_strip_slot(g,Val(B),i,j,k)
    E,Q = s.E[C],s.Q[C]
    @inbounds begin
        E[i,j,k] = held[1]
        _yee3_pole_restore!(Q,held[2],i,j,k,g.poles)
        sa==0 || (s.psiE[2C-1][ia...] = held[3])
        sb==0 || (s.psiE[2C][ib...] = held[4])
        da = s.H[B][i,j,k] - s.H[B][i-(A==1),j-(A==2),k-(A==3)]
        db = s.H[A][i,j,k] - s.H[A][i-(B==1),j-(B==2),k-(B==3)]
        wa = _yee3_stretch!(s.psiE[2C-1],profiles.e,g,Val(A),Val(false),i,j,k,da)
        wb = _yee3_stretch!(s.psiE[2C],profiles.e,g,Val(B),Val(false),i,j,k,db)
        m = _yee3_material_index(amp,i,j,k)
        old = E[i,j,k]
        update = _yee3_drive_term(_yee3_coeff(amp.cb,m),wa-wb,amplitude)
        new = _yee3_feedback(_yee3_coeff(amp.ca,m)*old + update,
                             amp.cp,Q,m,i,j,k,g.poles)
        E[i,j,k] = new
        _yee3_relax!(Q,pol.c1,pol.c0,pol.c2,old,new,m,i,j,k,g.poles)
    end
    return nothing
end

@inline function _yee3_drive_source!(s,amp,pol,profiles,g,source,amplitude,held)
    u = source[4]
    u==1 && return _yee3_drive_edge!(s,amp,pol,profiles,g,source,amplitude,held,Val(1))
    u==2 && return _yee3_drive_edge!(s,amp,pol,profiles,g,source,amplitude,held,Val(2))
    return _yee3_drive_edge!(s,amp,pol,profiles,g,source,amplitude,held,Val(3))
end

# `amp` holds the Ampère coefficients ca, cb and cp. `pol` holds the pole
# recurrences c1, c0 and c2. Reverse differentiation can then treat the
# latter as constants when only permittivity and conductivity vary.
function _yee3_native_step!(s,amp,pol,profiles,g,source,amplitude)
    planes = 1:g.n[3]
    _yee3_hsweeps!(s,profiles,g,planes)
    held = _yee3_hold_source(s,g,source)
    _yee3_esweeps!(s,amp,pol,profiles,g,planes)
    _yee3_drive_source!(s,amp,pol,profiles,g,source,amplitude,held)
    return nothing
end

_yee3_native_step!(s,dc,profiles,g,source,amplitude) =
    _yee3_native_step!(s,dc,dc,profiles,g,source,amplitude)

# The step of the forward solver, with the bits of `_yee3_native_step!`.
function _yee3_fast_step!(s,amp,pol,profiles,g,source,amplitude)
    planes = 1:g.n[3]
    _yee3_fast_hphase!(s,profiles,g,planes)
    held = _yee3_hold_source(s,g,source)
    _yee3_fast_ephase!(s,amp,pol,profiles,g,planes)
    _yee3_drive_source!(s,amp,pol,profiles,g,source,amplitude,held)
    return nothing
end

@inline _yee3_plane_chunk(t,tasks,nz) = (((t-1)*nz)÷tasks+1):((t*nz)÷tasks)

function _yee3_threaded_step!(s,dc,profiles,g,source,amplitude,flush=true)
    nz = g.n[3]
    tasks = min(Threads.nthreads(),nz)
    # Each task owns complete z planes. A sweep writes only its own planes.
    # The subnormal mode belongs to the thread, so every task sets it.
    Threads.@threads :dynamic for t in 1:tasks
        _field_mode_3d(() -> _yee3_fast_hphase!(s,profiles,g,_yee3_plane_chunk(t,tasks,nz)), flush)
    end
    held = _yee3_hold_source(s,g,source)
    Threads.@threads :dynamic for t in 1:tasks
        _field_mode_3d(() -> _yee3_fast_ephase!(s,dc,dc,profiles,g,_yee3_plane_chunk(t,tasks,nz)), flush)
    end
    # As in the serial step, so that both give the same bits.
    _field_mode_3d(() -> _yee3_drive_source!(s,dc,dc,profiles,g,source,amplitude,held), flush)
    return nothing
end

# `rec` records the receivers of step n (native: after the step; device: see
# `_yee3_late!`, so the caller records the last device step itself). `tape`
# names the cells of the device reverse-sweep tape.
function _yee3_step!(ctx,s,source,input,rec=nothing,n=0;tape=nothing)
    # A single assignment keeps the captured value out of a heap box.
    amplitude = input isa _Yee3Drive ? input : eltype(ctx.dc.ca)(input)
    if ctx.native === Val(true)
        if ctx.threaded
            _yee3_threaded_step!(s,ctx.dc,ctx.profiles,ctx.g,source,amplitude,ctx.flush)
        else
            _field_mode_3d(() -> _yee3_fast_step!(s,ctx.dc,ctx.dc,ctx.profiles,ctx.g,source,amplitude), ctx.flush)
        end
        if !isnothing(rec)
            @inbounds for r in eachindex(rec.points)
                rec.values[n,r] = _yee3_read(s,rec.points[r]...)
            end
        end
    else
        stride = prod(ctx.g.n)
        if n > 1 && !(isnothing(rec) && isnothing(tape))
            ctx.hkernel(s,ctx.profiles,ctx.g,(; rec,tape,n=n-1,stride);ndrange=ctx.g.n)
        else
            ctx.hkernel(s,ctx.profiles,ctx.g,nothing;ndrange=ctx.g.n)
        end
        early = isnothing(rec) ? nothing : (; rec,n,stride)
        ctx.ekernel(s,ctx.dc,ctx.profiles,ctx.g,source,amplitude,early;ndrange=ctx.g.n)
    end
    return nothing
end

# Specialize the complete time loop once for the chosen material storage,
# active PML axes and recorder, all of which are selected during setup.
function _yee3_record_shot!(ctx,state,source,density,rec)
    for n in eachindex(density)
        _count_point(_POINT_FORWARD_3D,1,0)
        _yee3_step!(ctx,state,source,density[n],rec,n)
        _count_point(_POINT_FORWARD_3D,1,1)
    end
    ctx.native === Val(true) || isempty(density) ||
        ctx.gather(state.E,state.H,rec,length(density);ndrange=length(rec.nodes))
    _yee3_synchronize(ctx.backend)
    return nothing
end

function _yee3_recorder(ctx,grid,points,nt,T)
    isempty(points) && throw(ArgumentError("supply at least one receiver"))
    rx = [_yee3_point(grid,p) for p in points]
    values = _yee3_allocate(ctx.backend,T,(nt,length(rx)))
    ctx.native === Val(true) && return (; points=rx,values)
    linear = LinearIndices(ctx.g.n)
    index_type = length(linear)<=typemax(Int32) ? Int32 : Int64
    nodes = Vector{index_type}(undef,length(rx))
    components = Vector{UInt8}(undef,length(rx))
    @inbounds for r in eachindex(rx)
        i,j,k,u = rx[r]
        nodes[r],components[r] = linear[i,j,k],u
    end
    return (; nodes=_yee3_upload(ctx.backend,nodes),components=_yee3_upload(ctx.backend,components),values)
end

# Specialize the activity test once per component, outside the voxel loop.
function _yee3_initial_component!(dest,values,n,mag,component::Val)
    size(values)==n || throw(DimensionMismatch("initial field must match the Yee grid"))
    # The host workspace owns its arrays. Other backends still transfer a
    # complete checked component after clearing the inactive entries.
    # Indexed and permuted views of a host array can also copy directly.
    on_host = values isa StridedArray ||
              (values isa Union{SubArray,PermutedDimsArray} && parent(values) isa Array)
    host = dest isa Array && on_host ? copyto!(dest,values) : Array{eltype(dest),3}(values)
    all(isfinite,host) || throw(ArgumentError("initial fields must be finite"))
    @inbounds for I in CartesianIndices(host)
        i,j,k = Tuple(I)
        active = mag ? _yee3_hactive(component,i,j,k,n) : _yee3_eactive(component,i,j,k,n)
        active || (host[I]=0)
    end
    host === dest || copyto!(dest,host)
    return nothing
end

function _yee3_initialize!(s,g,initial,reset)
    if reset
        for group in s, field in group
            fill!(field,zero(eltype(field)))
        end
    end
    isnothing(initial) && return nothing
    hasproperty(initial,:E) && hasproperty(initial,:H) ||
        throw(ArgumentError("initial_fields must contain E and H component triples"))
    for (mag,components,destination) in ((false,initial.E,s.E),(true,initial.H,s.H))
        length(components)==3 || throw(DimensionMismatch("initial field needs three components"))
        for c in 1:3
            _yee3_initial_component!(destination[c],components[c],g.n,mag,Val(c))
        end
    end
    return nothing
end

"""
    forward3d(grid, model, source, receivers, waveform; backend=nothing,
              precision, initial_fields=nothing)

Simulate all six electromagnetic components. The impressed electric dipole
current moment `waveform[n]` has units A·m and acts at `(n-1/2)dt` along
the source edge. Ampère's law subtracts its current density, obtained by
division by the voxel volume. Columns of the returned host matrix follow
the receiver list, including repeated points. Row `n` samples E at
`n*dt` in V/m and H at `(n-1/2)*dt` in A/m.

The native CPU path and KernelAbstractions kernels share the same Yee
curls and constitutive updates. A backend selects portable device kernels.
Field precision defaults to Float64 on capable backends and otherwise
Float32. Optional `initial_fields=(E=(Ex,Ey,Ez), H=(Hx,Hy,Hz))` contains
six grid-sized arrays at times zero and `-dt/2`, respectively. Inactive
padding and outer tangential electric edges are zeroed. Polarization and
CPML memories start at zero. The passive Debye update integrates a linear
electric field over each step against the exponential relaxation kernel.
"""
function forward3d(grid::YeeGrid3D,model::DebyeModel3D,source::YeePoint3D,receivers,waveform;
                   backend=nothing,precision::Type=_field_precision(backend),initial_fields=nothing)
    return only(forward3d_survey(grid,model,(source,),(receivers,),(waveform,);
                                 backend,precision,initial_fields))
end

"""
    forward3d_survey(grid, model, sources, receiver_lists, waveforms; kwargs...)

Propagate independent shots with a shared material and grid. Each shot
can have its own duration, electric source orientation and receiver list.
Material coefficients, CPML profiles and one field workspace are reused.
The same optional initial fields apply independently to every shot. The
keywords `backend`, `precision` and `initial_fields` are those of [`forward3d`](@ref).
"""
function forward3d_survey(grid::YeeGrid3D,model::DebyeModel3D,sources,receiver_lists,waveforms;
                          backend=nothing,precision::Type=_field_precision(backend),initial_fields=nothing)
    nshots = length(sources)
    nshots>0 || throw(ArgumentError("supply at least one 3D shot"))
    nshots==length(receiver_lists)==length(waveforms) || throw(DimensionMismatch("one source, gather and waveform per shot"))
    ctx = _yee3_prepare(grid,model,backend,precision;compact=true)
    state = _yee3_state(ctx.backend,ctx.g,length(model.strengths),precision)
    out = Vector{Matrix{precision}}(undef,nshots)
    volume = _yee3_volume(grid.spacing)
    for (shot,(point,receivers,wave)) in enumerate(zip(sources,receiver_lists,waveforms))
        source = _yee3_point(grid,point;source=true)
        density = _yee3_density(wave,volume,precision)
        rec = _yee3_recorder(ctx,grid,receivers,length(wave),precision)
        _yee3_initialize!(state,ctx.g,initial_fields,shot>1)
        _yee3_record_shot!(ctx,state,source,density,rec)
        samples = rec.values isa Matrix{precision} ? rec.values : Array(rec.values)
        out[shot] = _checked_wavefield(samples)
    end
    return out
end
