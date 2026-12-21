//! Camera, lights and drawable objects that make up a world.

use glyghreal_terminal::Rgb;

use crate::camera::Camera;
use crate::light::{Light, LightKind, Material, linear_to_rgb, shade_with_visibility};
use crate::math::Mat4;
use crate::mesh::Mesh;
use crate::raster::Framebuffer;
use crate::shadow::ShadowMap;

/// A drawable object: mesh, material and world transform.
#[derive(Clone, Debug)]
pub struct Object {
    pub mesh: Mesh,
    pub material: Material,
    pub transform: Mat4,
}

impl Object {
    /// Builds an object.
    pub fn new(mesh: Mesh, material: Material, transform: Mat4) -> Self {
        Self {
            mesh,
            material,
            transform,
        }
    }
}

/// A complete 3D world.
#[derive(Clone, Debug)]
pub struct Scene {
    pub camera: Camera,
    pub lights: Vec<Light>,
    pub objects: Vec<Object>,
}

impl Scene {
    /// Creates an empty scene seen through `camera`.
    pub fn new(camera: Camera) -> Self {
        Self {
            camera,
            lights: Vec::new(),
            objects: Vec::new(),
        }
    }

    pub fn add_light(&mut self, light: Light) {
        self.lights.push(light);
    }

    pub fn add_object(&mut self, object: Object) {
        self.objects.push(object);
    }

    /// Draws every object into `framebuffer`.
    ///
    /// `aspect` is the display aspect ratio; a terminal skews it by the cell
    /// aspect. `shadow` darkens directional lights for hidden points.
    pub fn draw(&self, framebuffer: &mut Framebuffer, aspect: f32, shadow: Option<&ShadowMap>) {
        framebuffer.clear(Rgb::BLACK);
        let view_projection = self.camera.view_projection(aspect);
        let eye = self.camera.position;

        for object in &self.objects {
            let material = object.material;
            let lights = self.lights.as_slice();
            framebuffer.draw_mesh(
                &object.mesh,
                object.transform,
                view_projection,
                |fragment| {
                    let normal = fragment.normal.normalize_or_zero();
                    let view = (eye - fragment.world).normalize_or_zero();
                    let surface = Material {
                        albedo: fragment.albedo,
                        ..material
                    };
                    let lit = shade_with_visibility(
                        fragment.world,
                        normal,
                        view,
                        surface,
                        lights,
                        |light| {
                            let casts_shadow = matches!(light.kind, LightKind::Directional { .. });
                            match shadow {
                                Some(map)
                                    if casts_shadow && !map.is_lit(fragment.world, normal) =>
                                {
                                    0.0
                                }
                                _ => 1.0,
                            }
                        },
                    );
                    linear_to_rgb(lit)
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    fn camera() -> Camera {
        Camera::new(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 60f32.to_radians())
    }

    #[test]
    fn empty_scene_clears_to_black() {
        let scene = Scene::new(camera());
        let mut framebuffer = Framebuffer::new(8, 8);
        framebuffer.clear(Rgb::RED);
        scene.draw(&mut framebuffer, 1.0, None);
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::BLACK));
    }

    #[test]
    fn objects_are_drawn() {
        let mut scene = Scene::new(camera());
        scene.add_light(Light::directional(-Vec3::Z, Rgb::WHITE, 1.0));
        scene.add_object(Object::new(Mesh::cube(), Material::DEFAULT, Mat4::IDENTITY));

        let mut framebuffer = Framebuffer::new(80, 24);
        scene.draw(&mut framebuffer, 80.0 / 24.0, None);
        assert!(framebuffer.color().iter().any(|color| *color != Rgb::BLACK));
    }

    #[test]
    fn lights_change_the_result() {
        let mut lit = Scene::new(camera());
        lit.add_light(Light::directional(-Vec3::Z, Rgb::WHITE, 1.0));
        lit.add_object(Object::new(Mesh::cube(), Material::DEFAULT, Mat4::IDENTITY));

        let mut dark = Scene::new(camera());
        dark.add_object(Object::new(Mesh::cube(), Material::DEFAULT, Mat4::IDENTITY));

        let mut lit_buffer = Framebuffer::new(80, 24);
        lit.draw(&mut lit_buffer, 80.0 / 24.0, None);
        let mut dark_buffer = Framebuffer::new(80, 24);
        dark.draw(&mut dark_buffer, 80.0 / 24.0, None);

        let lit_sum: u32 = lit_buffer
            .color()
            .iter()
            .map(|c| u32::from(c.r) + u32::from(c.g) + u32::from(c.b))
            .sum();
        let dark_sum: u32 = dark_buffer
            .color()
            .iter()
            .map(|c| u32::from(c.r) + u32::from(c.g) + u32::from(c.b))
            .sum();
        assert!(lit_sum > dark_sum);
    }
}
